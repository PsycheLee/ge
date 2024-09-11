/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fixpipe_addinputstrategy.h"
#include <memory>
#include <sstream>
#include <set>
#include "common/aicore_util_constants.h"
#include "common/configuration.h"
#include "common/fe_fp16_t.h"
#include "common/math_util.h"
#include "common/op_info_common.h"
#include "platform/platform_info.h"
#include "fixpipe_common.h"
#include "fixpipe_pass.h"
#include "expand_dimension.h"
#include "graph/node.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
namespace {
const std::string ATTR_OUTDTYPE = "dequantouttype";
const std::string kVectorMulScalar = "VectorMulScalar";
const std::string kSetQuantScale = "SetQuantScale";
const std::string kSetQuantOffsetScale = "SetQuantOffsetScale";
constexpr char const *kAttrSingleOp = "_is_single_op";
constexpr char const *kAttrReluOPType = "_relu_op_type";
constexpr char const *kAttrQuantOutputDtype = "_quant_output_data_type";
constexpr char const *kAttrInputStrategy = "_input_strategy";
constexpr int64_t kInputStrategy21 = 21;
constexpr int64_t kInputStrategy51 = 51;
constexpr int64_t kInputStrategy52 = 52;
const uint32_t kCantMuls = 0U;
const uint32_t kHasScalarShape = 1U;
const uint32_t kIsSameShape = 2U;
const uint32_t kCanUseBrocastMuls = 3U;
const std::set<std::string> kLutOpTypeSet = {"Tanh", "Elu", "Sigmoid"};

template <typename T>
ge::NodePtr CreateScalarConstNode(const T value, const ge::DataType data_type, ge::ComputeGraph &graph) {
  ge::GeShape scalar_shape({1});
  ge::GeTensorDesc tensor_desc(scalar_shape, ge::FORMAT_ND, data_type);
  tensor_desc.SetOriginDataType(data_type);
  tensor_desc.SetOriginFormat(ge::FORMAT_ND);
  tensor_desc.SetOriginShape(scalar_shape);
  ge::GeTensorPtr tensor_ptr = nullptr;
  FE_MAKE_SHARED(tensor_ptr = std::make_shared<ge::GeTensor>(tensor_desc), return nullptr);
  if (tensor_ptr->SetData(reinterpret_cast<const uint8_t *>(&value), sizeof(T)) != ge::GRAPH_SUCCESS) {
    FE_LOGE("Failed to set data to tensor ptr.");
    return nullptr;
  }
  ge::OpDescPtr op_desc = ge::OpDescUtils::CreateConstOp(tensor_ptr);
  FE_CHECK(op_desc == nullptr, FE_LOGE("Failed to create scalar const op desc."), return nullptr);
  return graph.AddNode(op_desc);
}
}

template <typename T>
Status FixPipeAddInputBase::UpdateSalarInput(ge::GeTensorDescPtr tensor_desc, T value,
                                             ge::GeTensorPtr tensornode, const ge::DataType &data_type) const {
  int data_size = ge::GetSizeByDataType(data_type);
  if (data_size == 0) {
    return FAILED;
  }
  ge::GeShape shape{};
  FE_LOGD("value = %f data size = %d", static_cast<float>(value), data_size);
  tensor_desc->SetDataType(data_type);
  tensor_desc->SetOriginDataType(data_type);
  tensor_desc->SetShape(shape);
  tensor_desc->SetOriginShape(shape);
  tensor_desc->SetFormat(ge::FORMAT_ND);
  tensor_desc->SetOriginFormat(ge::FORMAT_ND);
  if (tensornode->SetData(reinterpret_cast<uint8_t *>(&value), data_size) != SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}

ge::NodePtr FixPipeAddInputBase::CreateNewDataNodeOnly(ge::ComputeGraph &graph, ge::GeTensorDescPtr tensor_desc,
                                                       ge::GeTensorPtr tensornode, const std::string &op_name) const {
  FE_LOGD("fixpipenode name = %s", op_name.c_str());
  ge::OpDescPtr newdatadesc = nullptr;
  FE_MAKE_SHARED(newdatadesc = std::make_shared<ge::OpDesc>(op_name, CONSTANT), return nullptr);
  (void)ge::AttrUtils::SetBool(newdatadesc, kAttrSingleOp, true);
  (void)ge::AttrUtils::SetBool(newdatadesc, ge::ATTR_NAME_IS_ORIGINAL_INPUT, true);
  if (newdatadesc->AddOutputDesc(*tensor_desc) != ge::GRAPH_SUCCESS) {
    FE_LOGD("AddOutputDesc Failed");
    return nullptr;
  }
  if (!ge::AttrUtils::SetTensor(newdatadesc, ge::ATTR_NAME_WEIGHTS, tensornode)) {
    FE_LOGD("SetTensor = null");
    return nullptr;
  }
  ge::NodePtr newdatanode = graph.AddNode(newdatadesc);
  return newdatanode;
}

Status FixPipeAddInputBase::CreateNewDataNodeDirect(ge::ComputeGraph &graph, ge::GeTensorDescPtr tensor_desc,
                                                    ge::GeTensorPtr tensornode,
                                                    const FixPipeFunctionParamPtr &functpara) const {
  ge::NodePtr fixpipenode = functpara->GetFixpipeNode();
  int input_index = functpara->GetParaIndex();
  std::string op_name = fixpipenode->GetName() + "_" +  functpara->GetInputName();
  auto newdatanode = CreateNewDataNodeOnly(graph, tensor_desc, tensornode, op_name);
  if (newdatanode == nullptr || newdatanode->GetOutDataAnchor(0) == nullptr ||
      fixpipenode->GetInDataAnchor(input_index) == nullptr) {
    FE_LOGD("GetOutDataAnchor GetInDataAnchor = null ");
    return FAILED;
  }
  if (ge::GraphUtils::AddEdge(newdatanode->GetOutDataAnchor(0), fixpipenode->GetInDataAnchor(input_index)) !=
      ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelkDataEdge] Fail to add edge between src node[%s] and dst node[%s].",
                    newdatanode->GetName().c_str(), fixpipenode->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

bool FixPipeAddInputBase::IsScalar(const ge::GeShape &origin_shape) {
  if (origin_shape.GetShapeSize() == 0 || origin_shape.GetShapeSize() == 1) {
    return true;
  }
  return false;
}
Status FixPipeAddInputBase::UpdateVectorMulsOutputTensorDesc(const ge::GeTensorDescPtr &prenode_inputdesc,
                                                             const ge::GeTensorDescPtr &postnode_inputdesc,
                                                             ge::GeTensorDesc &out_tensor_desc) const {
  const ge::GeShape prenode_input_shape = prenode_inputdesc->GetOriginShape();
  const ge::GeShape postnode_input_shape = postnode_inputdesc->GetOriginShape();
  out_tensor_desc.SetDataType(ge::DT_FLOAT);
  out_tensor_desc.SetOriginDataType(ge::DT_FLOAT);
  FE_LOGD("desc1 dims = %s %s  desc2 dims = %s %s",
          prenode_inputdesc->GetOriginShape().ToString().c_str(),
          prenode_inputdesc->GetShape().ToString().c_str(),
          postnode_inputdesc->GetOriginShape().ToString().c_str(),
          postnode_inputdesc->GetShape().ToString().c_str());
  auto canContinueMuls = IsSameShape(prenode_inputdesc, postnode_inputdesc);
  if (canContinueMuls == kCantMuls) {
    FE_LOGW("shape1 != shape2");
    return FAILED;
  }
  if (canContinueMuls == kCanUseBrocastMuls) {
    FE_LOGD("UpdateVectorMulsOutputTensorDesc can use brocast");
    if (IsScalar(prenode_input_shape)) {
      FE_LOGD("UpdateVectorMulsOutputTensorDesc prenode inputshape is scalar");
      out_tensor_desc.SetOriginShape(postnode_input_shape);
    } else {
      FE_LOGD("UpdateVectorMulsOutputTensorDesc postnode inputshape is scalar");
      out_tensor_desc.SetOriginShape(prenode_input_shape);
    }
    auto broadcastshape = GetBroadcastShape(prenode_inputdesc->GetShape(), postnode_inputdesc->GetShape());
    FE_LOGD("UpdateVectorMulsOutputTensorDesc can use brocast:%s", broadcastshape.ToString().c_str());
    out_tensor_desc.SetShape(broadcastshape);
  } else if (canContinueMuls == kIsSameShape) {
    FE_LOGD("UpdateVectorMulsOutputTensorDesc issameshape");
    out_tensor_desc.SetShape(prenode_inputdesc->GetShape());
    out_tensor_desc.SetOriginShape(prenode_input_shape);
  } else {
    FE_LOGD("UpdateVectorMulsOutputTensorDesc one inputshape isscalar");
    if (IsScalar(prenode_input_shape)) {
      FE_LOGD("UpdateVectorMulsOutputTensorDesc prenode inputshape isscalar");
      out_tensor_desc.SetShape(postnode_inputdesc->GetShape());
      out_tensor_desc.SetOriginShape(postnode_input_shape);
    } else {
      FE_LOGD("UpdateVectorMulsOutputTensorDesc postnode inputshape isscalar");
      out_tensor_desc.SetShape(prenode_inputdesc->GetShape());
      out_tensor_desc.SetOriginShape(prenode_input_shape);
    }
  }
  FE_LOGD("UpdateVectorMulsOutputTensorDesc successfully");
  return SUCCESS;
}
Status FixPipeAddInputBase::CreateAndUpdateVectorMulsInput(ge::ComputeGraph &graph,
                                                           const FixPipeFunctionParamPtr &functpara,
                                                           const FixPipeNodeInfo &postfuzednode,
                                                           const FixPipeNodeInfo &tofuzednode,
                                                           std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("CreateAndUpdateVectorMulsInput start");
  auto tofuze_node = tofuzednode.GetNode();
  auto post_fuze_node = postfuzednode.GetNode();
  if (FixpipeComm::CheckPeerOutNode(tofuze_node, 1) != SUCCESS ||
      FixpipeComm::CheckPeerOutNode(post_fuze_node, 1) != SUCCESS) {
    return FAILED;
  }
  ge::NodePtr fixpipenode = functpara->GetFixpipeNode();
  ge::OpDescPtr newopdesc = nullptr;
  int input_index = functpara->GetParaIndex();
  FE_MAKE_SHARED(newopdesc = std::make_shared<ge::OpDesc>(
                     fixpipenode->GetName() + "VectorMuls" + functpara->GetInputName(), "VectorMuls"),
                 return FAILED);
  (void)ge::AttrUtils::SetBool(newopdesc, kAttrSingleOp, true);
  auto tufuzenode_inputdesc = tofuze_node->GetOpDesc()->MutableInputDesc(1);
  auto postnode_inputdesc = post_fuze_node->GetOpDesc()->MutableInputDesc(1);
  if (tufuzenode_inputdesc == nullptr || postnode_inputdesc == nullptr) {
    return FAILED;
  }
  ge::GeTensorDesc out_tensor_desc = tufuzenode_inputdesc->Clone();
  if (UpdateVectorMulsOutputTensorDesc(tufuzenode_inputdesc, postnode_inputdesc, out_tensor_desc) != SUCCESS) {
    return FAILED;
  }
  newopdesc->AddOutputDesc("y", out_tensor_desc);
  newopdesc->AddInputDesc("x1", *(tufuzenode_inputdesc));
  newopdesc->AddInputDesc("x2", *(postnode_inputdesc));
  ge::NodePtr newopnode = graph.AddNode(newopdesc);
  auto inputnode = tofuze_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  auto anotherinput = post_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  fixpipenode->GetOpDesc()->UpdateInputDesc(input_index, out_tensor_desc);
  if (!FixpipeComm::AddEdges(inputnode->GetOutDataAnchor(0), newopnode->GetInDataAnchor(0), inputnode, newopnode) ||
      !FixpipeComm::AddEdges(anotherinput->GetOutDataAnchor(0), newopnode->GetInDataAnchor(1),
                             anotherinput, newopnode) ||
      !FixpipeComm::AddEdges(newopnode->GetOutDataAnchor(0), fixpipenode->GetInDataAnchor(input_index),
                             newopnode, fixpipenode)) {
    return FAILED;
  }
  return SUCCESS;
}

template <typename T>
Status FixPipeAddInputBase::CreateAndUpdateVectorMulScalarInput(ge::ComputeGraph &graph,
                                                                const FixPipeFunctionParamPtr &functpara,
                                                                const FixPipeNodeInfo &prefuzednode, const T &value,
                                                                std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  auto pre_fuzed_node = prefuzednode.GetNode();
  if (FixpipeComm::CheckPeerOutNode(pre_fuzed_node, 1) != SUCCESS) {
    return FAILED;
  }
  ge::NodePtr fixpipenode = functpara->GetFixpipeNode();
  ge::OpDescPtr newopdesc = nullptr;
  int input_index = functpara->GetParaIndex();
  FE_MAKE_SHARED(newopdesc = std::make_shared<ge::OpDesc>(
                     fixpipenode->GetName() + kVectorMulScalar + functpara->GetInputName(), kVectorMulScalar),
                 return FAILED);

  (void)ge::AttrUtils::SetBool(newopdesc, kAttrSingleOp, true);
  auto prenode_inputdesc = pre_fuzed_node->GetOpDesc()->MutableInputDesc(1);
  if (prenode_inputdesc == nullptr) {
    return FAILED;
  }
  ge::GeTensorDesc out_tensor_desc = prenode_inputdesc->Clone();
  if (functpara->GetDataType() != ge::DT_UNDEFINED) {
    out_tensor_desc.SetDataType(functpara->GetDataType());
    out_tensor_desc.SetOriginDataType(functpara->GetDataType());
  }
  newopdesc->AddOutputDesc("y", out_tensor_desc);
  newopdesc->AddInputDesc("x1", *(prenode_inputdesc));
  ge::AttrUtils::SetFloat(newopdesc, kAttrScale, static_cast<float>(value));
  FE_LOGD("DealDequantInput scale = %f", static_cast<float>(value));
  ge::NodePtr newopnode = graph.AddNode(newopdesc);
  auto inputnode = pre_fuzed_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  fixpipenode->GetOpDesc()->UpdateInputDesc(input_index, out_tensor_desc);
  if (!FixpipeComm::AddEdges(inputnode->GetOutDataAnchor(0), newopnode->GetInDataAnchor(0), inputnode, newopnode) ||
      !FixpipeComm::AddEdges(newopnode->GetOutDataAnchor(0), fixpipenode->GetInDataAnchor(input_index),
                             newopnode, fixpipenode)) {
    return FAILED;
  }
  return SUCCESS;
}

ge::OpDescPtr FixPipeAddInputBase::CreateVectorMulsOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                                          const ge::OpDescPtr &post_op_desc) const {
  FE_LOGD("Begin to create VectorMuls host op[%s].", op_name.c_str());
  ge::OpDescPtr op_desc = nullptr;
  FE_MAKE_SHARED(op_desc = std::make_shared<ge::OpDesc>(op_name, "VectorMuls"), return nullptr);
  (void)ge::AttrUtils::SetBool(op_desc, kAttrSingleOp, true);
  auto tufuzenode_inputdesc = pre_op_desc->MutableInputDesc(1);
  auto postnode_inputdesc = post_op_desc->MutableInputDesc(1);
  if (tufuzenode_inputdesc == nullptr || postnode_inputdesc == nullptr) {
    FE_LOGD("Input1 of pre node or post node is null");
    return nullptr;
  }
  ge::GeTensorDesc out_tensor_desc = tufuzenode_inputdesc->Clone();
  if (UpdateVectorMulsOutputTensorDesc(tufuzenode_inputdesc, postnode_inputdesc, out_tensor_desc) != SUCCESS) {
    return nullptr;
  }
  op_desc->AddInputDesc("x1", *(tufuzenode_inputdesc));
  op_desc->AddInputDesc("x2", *(postnode_inputdesc));
  op_desc->AddOutputDesc("y", out_tensor_desc);
  FE_LOGD("Host op[%s, %s] has been created.", op_desc->GetName().c_str(), op_desc->GetType().c_str());
  return op_desc;
}

ge::OpDescPtr FixPipeAddInputBase::CreateVectorMulScalarOpDesc(const std::string &op_name,
                                                               const ge::OpDescPtr &pre_op_desc,
                                                               const ge::OpDescPtr &post_op_desc,
                                                               const ge::DataType &data_type) {
  FE_LOGD("Begin to create VectorMulScalar host op[%s].", op_name.c_str());
  ge::OpDescPtr op_desc = nullptr;
  FE_MAKE_SHARED(op_desc = std::make_shared<ge::OpDesc>(op_name, kVectorMulScalar), return nullptr);

  (void)ge::AttrUtils::SetBool(op_desc, kAttrSingleOp, true);
  float negative_slope = 0.0;
  (void)ge::AttrUtils::GetFloat(post_op_desc, ATTR_NEGATIVE_SLOPE, negative_slope);
  FE_LOGD("Post fuzed node is [%s, %s], negative_slope[%f].",
          post_op_desc->GetName().c_str(), post_op_desc->GetType().c_str(), negative_slope);
  (void)ge::AttrUtils::SetFloat(op_desc, kAttrScale, negative_slope);

  ge::ConstGeTensorDescPtr prenode_inputdesc = pre_op_desc->GetInputDescPtr(1);
  if (prenode_inputdesc == nullptr) {
    return nullptr;
  }
  ge::GeTensorDesc out_tensor_desc = prenode_inputdesc->Clone();
  if (data_type != ge::DT_UNDEFINED) {
    out_tensor_desc.SetDataType(data_type);
    out_tensor_desc.SetOriginDataType(data_type);
  }
  op_desc->AddOutputDesc("y", out_tensor_desc);
  op_desc->AddInputDesc("x1", *(prenode_inputdesc));
  FE_LOGD("Host op[%s, %s] has been created.", op_desc->GetName().c_str(), op_desc->GetType().c_str());
  return op_desc;
}

Status FixPipeAddInputBase::CreateAndRelinkCastNode(ge::ComputeGraph &graph,
                                                    const ge::NodePtr &inputnode,
                                                    const ge::NodePtr &outputnode,
                                                    const int &input_index,
                                                    std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  if (inputnode == nullptr || outputnode == nullptr) {
    return FAILED;
  }
  ge::OpDescPtr newopdesc = nullptr;
  FE_MAKE_SHARED(newopdesc = std::make_shared<ge::OpDesc>(
                 outputnode->GetName() + "INSERTCAST" + std::to_string(input_index), CAST),
                 return FAILED);
  (void)ge::AttrUtils::SetBool(newopdesc, kAttrSingleOp, true);
  auto prenode_outputdesc = inputnode->GetOpDesc()->MutableOutputDesc(0);
  if (prenode_outputdesc == nullptr) {
    return FAILED;
  }
  auto outnode_inputdesc = outputnode->GetOpDesc()->MutableInputDesc(input_index);
  if (outnode_inputdesc == nullptr) {
    return FAILED;
  }
  newopdesc->AddOutputDesc("y", *(outnode_inputdesc));
  newopdesc->AddInputDesc("x1", *(prenode_outputdesc));
  ge::NodePtr newopnode = graph.InsertNode(inputnode, newopdesc);
  if (newopnode == nullptr) {
    return FAILED;
  }
  if (!FixpipeComm::AddEdges(inputnode->GetOutDataAnchor(0), newopnode->GetInDataAnchor(0), inputnode, newopnode) ||
      !FixpipeComm::AddEdges(newopnode->GetOutDataAnchor(0), outputnode->GetInDataAnchor(input_index),
                             newopnode, outputnode)) {
    return FAILED;
  }
  return SUCCESS;
}

Status FixPipeAddInputBase::CloneVectorInput(ge::ComputeGraph &graph,
                                             const FixPipeNodeInfo &tofuzednode,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  ge::NodePtr fixpipenode = functpara->GetFixpipeNode();
  auto tofuze_node = tofuzednode.GetNode();
  auto tufuzenode_inputdesc = tofuze_node->GetOpDesc()->MutableInputDesc(1);
  if (tufuzenode_inputdesc == nullptr) {
    return FAILED;
  }
  int input_index = functpara->GetParaIndex();
  ge::GeTensorDesc cur_tensor_desc = tufuzenode_inputdesc->Clone();
  if (FixpipeComm::CheckPeerOutNode(tofuze_node, 1) != SUCCESS) {
    return FAILED;
  }
  auto inputnode = tofuze_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  bool need_insert_cast = false;
  if (functpara->GetDataType() != ge::DT_UNDEFINED &&
      cur_tensor_desc.GetDataType() != functpara->GetDataType()) {
    cur_tensor_desc.SetDataType(functpara->GetDataType());
    cur_tensor_desc.SetOriginDataType(functpara->GetDataType());
    need_insert_cast = true;
  }
  fixpipenode->GetOpDesc()->UpdateInputDesc(input_index, cur_tensor_desc);
  if (!need_insert_cast) {
    if (!FixpipeComm::AddEdges(inputnode->GetOutDataAnchor(0), fixpipenode->GetInDataAnchor(input_index),
                               inputnode, fixpipenode)) {
      return FAILED;
    }
    return SUCCESS;
  } else {
    return CreateAndRelinkCastNode(graph, inputnode, fixpipenode, input_index, new_nodes);
  }
}

template <typename T>
Status FixPipeAddInputBase::CreateAndUpdateSalarInput(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                                                      T value, const ge::DataType &data_type,
                                                      std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  ge::NodePtr fixpipenode = functpara->GetFixpipeNode();
  int input_index = functpara->GetParaIndex();
  ge::GeTensorDescPtr tensor_desc = fixpipenode->GetOpDesc()->MutableInputDesc(input_index);
  bool has_desc = true;
  if (tensor_desc == nullptr) {
    FE_LOGD("input = %d", input_index);
    ge::GeShape shape{};
    ge::GeTensorDesc fakedesc(shape, ge::FORMAT_ND, data_type);
    FE_MAKE_SHARED(tensor_desc = std::make_shared<ge::GeTensorDesc>(fakedesc), return FAILED);
    has_desc = false;
  }
  ge::GeTensorPtr tensor_node = nullptr;
  FE_MAKE_SHARED(tensor_node = std::make_shared<ge::GeTensor>(), return FAILED);
  tensor_node->SetTensorDesc(*tensor_desc);
  if (UpdateSalarInput<T>(tensor_desc, value, tensor_node, data_type) != SUCCESS) {
    return FAILED;
  }
  if (CreateNewDataNodeDirect(graph, tensor_desc, tensor_node, functpara) != SUCCESS) {
    return FAILED;
  }
  if (!has_desc) {
    fixpipenode->GetOpDesc()->UpdateInputDesc(input_index, *tensor_desc);
  }
  return SUCCESS;
}

Status FixPipeAddInputBase::CreateScalarInputNode(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                                                  const ge::NodePtr &first_node, const int64_t input_strategy) const {
  FE_CHECK_NOTNULL(first_node);
  float scale = 0.0;
  float offset = 0.0;
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_SCALE, scale);
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_OFFSET, offset);
  FE_LOGD("Offset and scale of node[%s, %s] is [%f] and [%f].",
          first_node->GetNamePtr(), first_node->GetTypePtr(), offset, scale);
  ge::NodePtr offset_node = CreateScalarConstNode(offset, ge::DT_FLOAT, graph);
  FE_CHECK_NOTNULL(offset_node);

  ge::NodePtr scale_node = CreateScalarConstNode(scale, ge::DT_FLOAT, graph);
  FE_CHECK_NOTNULL(scale_node);

  ge::NodePtr fixpipe_node = functpara->GetFixpipeNode();
  FE_CHECK_NOTNULL(fixpipe_node);

  // create set quant offset scale host op
  std::string set_data_op_name = fixpipe_node->GetName() + kSetQuantOffsetScale + functpara->GetInputName();
  ge::OpDescPtr set_quant_data_op = nullptr;
  FE_MAKE_SHARED(set_quant_data_op = std::make_shared<ge::OpDesc>(set_data_op_name, kSetQuantOffsetScale),
                 return FAILED);
  (void)set_quant_data_op->AddInputDesc(ATTR_OFFSET, offset_node->GetOpDesc()->GetOutputDesc(0));
  (void)set_quant_data_op->AddInputDesc(ATTR_SCALE, scale_node->GetOpDesc()->GetOutputDesc(0));
  ge::GeTensorDesc output_desc = offset_node->GetOpDesc()->GetOutputDesc(0);
  output_desc.SetDataType(ge::DT_UINT64);
  output_desc.SetOriginDataType(ge::DT_UINT64);
  (void)set_quant_data_op->AddOutputDesc("y", output_desc);
  (void)ge::AttrUtils::SetInt(set_quant_data_op, kAttrQuantOutputDtype,
                              static_cast<int64_t>(first_node->GetOpDesc()->GetOutputDescPtr(0)->GetDataType()));
  FE_LOGD("Output data type of first node[%s, %s] is [%s].", first_node->GetNamePtr(), first_node->GetTypePtr(),
          DTypeToStr(first_node->GetOpDesc()->GetOutputDescPtr(0)->GetDataType()).c_str());
  (void)ge::AttrUtils::SetInt(set_quant_data_op, kAttrInputStrategy, input_strategy);
  FE_LOGD("Set input strategy[%ld] for op[%s, %s].", input_strategy,
          set_quant_data_op->GetNamePtr(), set_quant_data_op->GetTypePtr());

  // create set quant offset scale node
  ge::NodePtr set_quant_data_node = graph.AddNode(set_quant_data_op);
  FE_CHECK_NOTNULL(set_quant_data_node);

  // update fixpipe input tensor desc
  (void)fixpipe_node->GetOpDesc()->UpdateInputDesc(static_cast<uint32_t>(functpara->GetParaIndex()), output_desc);

  // add edge
  (void)ge::GraphUtils::AddEdge(offset_node->GetOutDataAnchor(0), set_quant_data_node->GetInDataAnchor(0));
  (void)ge::GraphUtils::AddEdge(scale_node->GetOutDataAnchor(0), set_quant_data_node->GetInDataAnchor(1));
  (void)ge::GraphUtils::AddEdge(set_quant_data_node->GetOutDataAnchor(0),
                                fixpipe_node->GetInDataAnchor(static_cast<uint32_t>(functpara->GetParaIndex())));
  return SUCCESS;
}

void FixPipeAddInputBase::SetClipValue6(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                                        ge::DataType dst_datatype, std::vector<ge::NodePtr> &new_nodes) const {
  if (dst_datatype == ge::DT_FLOAT) {
    float clipvalue = kRelu6Value;
    CreateAndUpdateSalarInput<float>(graph, functpara, clipvalue, dst_datatype, new_nodes);
  } else if (dst_datatype == ge::DT_FLOAT16) {
    float relu6value_tmp = kRelu6Value;
    fe::fp16_t clipvalue(relu6value_tmp);
    FE_LOGD("clipvalue = %u", clipvalue.ToUInt16());
    CreateAndUpdateSalarInput<fe::fp16_t>(graph, functpara, clipvalue, dst_datatype, new_nodes);
  } else if (dst_datatype == ge::DT_INT8 || dst_datatype == ge::DT_INT4) {
    dst_datatype = ge::DT_FLOAT16;
    float relu6value_tmp = kRelu6Value;
    fe::fp16_t clipvalue(relu6value_tmp);
    FE_LOGD("clipvalue = %u", clipvalue.ToUInt16());
    CreateAndUpdateSalarInput<fe::fp16_t>(graph, functpara, clipvalue, dst_datatype, new_nodes);
  }
}

ge::NodePtr FixPipeAddInputBase::GetQuantScaleOffset(const FixPipePassInfo &match_pass,
                                                     const uint32_t &index,
                                                     float &scale, float &offset) const {
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, index)) {
    return nullptr;
  }
  auto node = match_pass.m_opnodes[index].GetNode();
  if (node == nullptr) {
    return nullptr;
  }
  (void)ge::AttrUtils::GetFloat(node->GetOpDesc(), ATTR_SCALE, scale);
  (void)ge::AttrUtils::GetFloat(node->GetOpDesc(), ATTR_OFFSET, offset);
  return node;
}

ge::OpDescPtr FixPipeAddInputBase::CreateQuantScaleOpDesc(const std::string &op_name,
                                                          const ge::OpDescPtr &pre_op_desc,
                                                          const ge::OpDescPtr &post_op_desc,
                                                          const ge::OpDescPtr &input2_op_desc) {
  FE_LOGD("Begin to create SetQuantScale Host op[%s].", op_name.c_str());
  // create set quant scale host op
  ge::OpDescPtr op_desc = nullptr;
  FE_MAKE_SHARED(op_desc = std::make_shared<ge::OpDesc>(op_name, kSetQuantScale), return nullptr);

  ge::ConstGeTensorDescPtr prenode_inputdesc = pre_op_desc->GetInputDescPtr(1);
  ge::ConstGeTensorDescPtr prenode_outputdesc = pre_op_desc->GetOutputDescPtr(0);
  if (prenode_inputdesc == nullptr || prenode_outputdesc == nullptr) {
    return nullptr;
  }

  ge::GeTensorDesc out_tensor_desc = prenode_inputdesc->Clone();
  out_tensor_desc.SetDataType(ge::DT_UINT64);
  out_tensor_desc.SetOriginDataType(ge::DT_UINT64);
  op_desc->AddInputDesc("x1", *(prenode_inputdesc));
  if (input2_op_desc != nullptr) {
    op_desc->AddInputDesc("x2", input2_op_desc->GetOutputDesc(0));
  }
  op_desc->AddOutputDesc("y", out_tensor_desc);

  // set attr
  float offset = 0.0;
  if (ge::AttrUtils::GetFloat(pre_op_desc, ATTR_OFFSET, offset)) {
    (void)ge::AttrUtils::SetFloat(op_desc, ATTR_OFFSET, offset);
    FE_LOGD("Set offset value [%f] for op[%s]", offset, op_name.c_str());
  }
  (void)ge::AttrUtils::SetInt(op_desc, ATTR_OUTDTYPE, static_cast<int64_t>(prenode_outputdesc->GetDataType()));
  (void)ge::AttrUtils::SetBool(op_desc, kAttrSingleOp, true);
  // set relu_op_type
  if (post_op_desc != nullptr) {
    (void)ge::AttrUtils::SetStr(op_desc, kAttrReluOPType, post_op_desc->GetType());
    FE_LOGD("Set attr[%s] value[%s] for op[%s]", kAttrReluOPType, post_op_desc->GetType().c_str(), op_name.c_str());
  }
  FE_LOGD("Host op[%s, %s] has been created.", op_desc->GetName().c_str(), op_desc->GetType().c_str());
  return op_desc;
}
Status FixPipeAddInputBase::DoWithClipReluInputWithSingleRelu6(ge::ComputeGraph &graph,
                                                               const FixPipePassInfo &match_pass,
                                                               const FixPipeFunctionParamPtr &functpara,
                                                               std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategyBase DoWithClipReluInputWithSingleRelu6");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  auto firstnode_outputdesc = first_node->GetOpDesc()->MutableOutputDesc(0);
  if (firstnode_outputdesc == nullptr) {
    return FAILED;
  }
  ge::DataType dst_datatype = firstnode_outputdesc->GetDataType();
  SetClipValue6(graph, functpara, dst_datatype, new_nodes);
  return SUCCESS;
}

bool FixPipeAddInputBase::CanShapeBroadcast(const ge::GeShape &shape1, const ge::GeShape &shape2) {
  FE_LOGD("Begin to check can two shape broadcast, shape1 dims = %zu %s, shape2 dims = %zu %s",
          shape1.GetDimNum(), shape1.ToString().c_str(), shape2.GetDimNum(), shape2.ToString().c_str());
  // The shapes are broadcastable if for each dimension either the sizes match
  // or one of the sizes is 1.
  if (shape1.GetDimNum() != shape2.GetDimNum()) {
    return false;
  }

  for (size_t i = 0U; i < shape1.GetDimNum(); ++i) {
    int64_t dim1 = shape1.GetDim(i);
    int64_t dim2 = shape2.GetDim(i);
    if (dim1 != dim2 && dim1 != 1 && dim2 != 1) {
      FE_LOGD("two shape can not broadcast");
      return false;
    }
  }
  FE_LOGD("two shape can broadcast");
  return true;
}

bool FixPipeAddInputBase::CanBroadcast(const ge::GeTensorDescPtr &tensor_desc1,
                                       const ge::GeTensorDescPtr &tensor_desc2) {
  return CanShapeBroadcast(tensor_desc1->GetShape(), tensor_desc2->GetShape());
}

void FixPipeAddInputBase::GetShapeAfterExpandDims(const ge::GeTensorDescPtr &tensor_desc, ge::GeShape &shape) {
  int64_t reshape_type_mask = 0;
  if (ge::AttrUtils::GetInt(tensor_desc, ge::ATTR_NAME_RESHAPE_TYPE_MASK, reshape_type_mask)) {
    transformer::ExpandDimension::ExpandDims(reshape_type_mask, shape);
  } else {
    ExpandDimension(tensor_desc->GetOriginFormat(), tensor_desc->GetFormat(), "", shape);
  }
}

ge::GeShape FixPipeAddInputBase::GetBroadcastShape(const ge::GeShape &shape1, const ge::GeShape &shape2) {
  if (!CanShapeBroadcast(shape1, shape2)) {
    return ge::GeShape();
  }
  auto rank = shape1.GetDimNum();
  auto dim_num1 = shape1.GetDims();
  auto dim_num2 = shape2.GetDims();
  // init broadcasted shape:0
  std::vector<int64_t> broadcastShape(rank, 0);
  // begin from last vetcor
  for (size_t i = 0U; i < rank; ++i) {
    auto dim1 = dim_num1[rank - 1 - i];
    auto dim2 = dim_num2[rank - 1 - i];
    if (dim1 == dim2) {
      broadcastShape[rank - 1 - i] = dim1;
    }
    else if (dim1 == 1) {
      broadcastShape[rank - 1 - i] = dim2;
    }
    else if (dim2 == 1) {
      broadcastShape[rank - 1 - i] = dim1;
    }
    else {
      return ge::GeShape(); // return empty means cant broadcast
    }
  }
  FE_LOGD("Get broadcastShape successfully.");
  return ge::GeShape(broadcastShape);
}

uint32_t FixPipeAddInputBase::IsSameShape(const ge::GeTensorDescPtr &tensor_desc1,
                                          const ge::GeTensorDescPtr &tensor_desc2) {
  if (tensor_desc1->GetShape() == tensor_desc2->GetShape()) {
    FE_LOGD("two tensor is same shape %s", tensor_desc1->GetShape().ToString().c_str());
    return kIsSameShape;
  } else if (tensor_desc1->GetOriginShape().GetShapeSize() == tensor_desc2->GetOriginShape().GetShapeSize()) {
    if (CanBroadcast(tensor_desc1, tensor_desc2)) {
      FE_LOGD("canbrocastshape with originshape size is same");
      return kCanUseBrocastMuls;
    }
    FE_LOGW("cant continue vectormuls with originshape is same");
    return kCantMuls;
  } else if (IsScalar(tensor_desc1->GetOriginShape()) || IsScalar(tensor_desc2->GetOriginShape())) {
    if (IsScalar(tensor_desc1->GetShape()) || IsScalar(tensor_desc2->GetShape())) {
      FE_LOGD("one shape is scalar");
      return kHasScalarShape;
    } else if (CanBroadcast(tensor_desc1, tensor_desc2)) {
      FE_LOGD("canbrocastshape with one shape is scalar");
      return kCanUseBrocastMuls;
    }
    FE_LOGW("cant continue vectormuls with one shape is scalar");
    return kCantMuls;
  } else if (CanBroadcast(tensor_desc1, tensor_desc2)) {
    FE_LOGD("just canbrocastshape");
    return kCanUseBrocastMuls;
  }
  FE_LOGW("cant continue vectormuls");
  return kCantMuls;
}

// quant
Status FixPipeAddInputStrategy21::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy21 precove quant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    FE_LOGW("First node index[%u] is invalid for size of matched nodes is [%zu].",
            functpara->GetFirstIndex(), match_pass.m_opnodes.size());
    return FAILED;
  }
  ge::NodePtr first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  Status ret = CreateScalarInputNode(graph, functpara, first_node, kInputStrategy21);
  FE_LOGD("Finish FixPipeAddInputStrategy21 precove quant, ret is [%u].", ret);
  return ret;
}

// dequant/requant
Status FixPipeAddInputStrategy22::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy22 dequant requant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto prefuzednode = match_pass.m_opnodes[functpara->GetFirstIndex()];
  auto pre_fuzed_node = prefuzednode.GetNode();
  if (FixpipeComm::CheckPeerOutNode(pre_fuzed_node, 1) != SUCCESS) {
    return FAILED;
  }
  ge::NodePtr fixpipenode = functpara->GetFixpipeNode();
  ge::OpDescPtr newopdesc = nullptr;
  int input_index = functpara->GetParaIndex();
  auto prenode_inputdesc = pre_fuzed_node->GetOpDesc()->MutableInputDesc(1);
  auto prenode_outdesc = pre_fuzed_node->GetOpDesc()->MutableOutputDesc(0);
  if (prenode_inputdesc == nullptr || prenode_outdesc == nullptr) {
    return FAILED;
  }
  ge::GeTensorDesc pre_tensor_desc = prenode_inputdesc->Clone();
  FE_MAKE_SHARED(newopdesc = std::make_shared<ge::OpDesc>(
                     fixpipenode->GetName() + "SetM1Dequant" + functpara->GetInputName(), "SetM1Dequant"),
                 return FAILED);
  (void)ge::AttrUtils::SetBool(newopdesc, kAttrSingleOp, true);
  pre_tensor_desc.SetDataType(ge::DT_UINT64);
  pre_tensor_desc.SetOriginDataType(ge::DT_UINT64);
  newopdesc->AddOutputDesc("y", pre_tensor_desc);
  newopdesc->AddInputDesc("x1", *(prenode_inputdesc));
  float offset = 0.0;
  if (ge::AttrUtils::GetFloat(pre_fuzed_node->GetOpDesc(), ATTR_OFFSET, offset)) {
    ge::AttrUtils::SetFloat(newopdesc, ATTR_OFFSET, offset);
    FE_LOGD("offset value = %f", offset);
  }
  (void)ge::AttrUtils::SetInt(newopdesc, ATTR_OUTDTYPE, static_cast<int>(prenode_outdesc->GetDataType()));
  ge::NodePtr newopnode = graph.AddNode(newopdesc);
  auto inputnode = pre_fuzed_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  fixpipenode->GetOpDesc()->UpdateInputDesc(input_index, pre_tensor_desc);
  if (!FixpipeComm::AddEdges(inputnode->GetOutDataAnchor(0), newopnode->GetInDataAnchor(0), inputnode, newopnode) ||
      !FixpipeComm::AddEdges(newopnode->GetOutDataAnchor(0), fixpipenode->GetInDataAnchor(input_index),
                             newopnode, fixpipenode)) {
    return FAILED;
  }
  return SUCCESS;
}

/**
 * Dequant + (relu) + (Quant)
 */
Status FixPipeAddInputStrategy23::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy23 add inputs begin.");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  ge::NodePtr pre_fuze_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  FE_CHECK_NOTNULL(pre_fuze_node);
  FE_LOGD("Pre fuzed node is [%s, %s]", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
  if (FixpipeComm::CheckPeerOutNode(pre_fuze_node, 1) != SUCCESS) {
    return FAILED;
  }
  ge::NodePtr fixpipe_node = functpara->GetFixpipeNode();
  FE_CHECK_NOTNULL(fixpipe_node);
  FE_LOGD("Fixpipe node is [%s, %s]", fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());

  ge::NodePtr post_fuze_node = nullptr;
  if (FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    post_fuze_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  }

  // create set quant scale host op
  std::string quant_scale_op_name = fixpipe_node->GetName() + kSetQuantScale + functpara->GetInputName();
  ge::OpDescPtr quant_scale_op_desc = CreateQuantScaleOpDesc(quant_scale_op_name, pre_fuze_node->GetOpDesc(),
                                                             post_fuze_node->GetOpDesc(), nullptr);
  FE_CHECK_NOTNULL(quant_scale_op_desc);
  ge::NodePtr quant_scale_node = graph.AddNode(quant_scale_op_desc);
  FE_CHECK_NOTNULL(quant_scale_node);
  FE_LOGD("Node[%s, %s] has been add to graph.",
          quant_scale_node->GetName().c_str(), quant_scale_node->GetType().c_str());
  fixpipe_node->GetOpDesc()->UpdateInputDesc(static_cast<uint32_t>(functpara->GetParaIndex()),
                                             quant_scale_node->GetOpDesc()->GetOutputDesc(0));
  // add edge
  int input_index = functpara->GetParaIndex();
  (void)ge::GraphUtils::AddEdge(pre_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                quant_scale_node->GetInDataAnchor(0));
  (void)ge::GraphUtils::AddEdge(quant_scale_node->GetOutDataAnchor(0), fixpipe_node->GetInDataAnchor(input_index));

  FE_LOGD("FixPipeAddInputStrategy23 finish adding inputs.");
  return SUCCESS;
}

/**
 * Dequant + LeakyRelu + (Quant)
 */
Status FixPipeAddInputStrategy24::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy24 add inputs begin.");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  ge::NodePtr pre_fuze_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  FE_CHECK_NOTNULL(pre_fuze_node);
  FE_LOGD("Pre fuzed node is [%s, %s]", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
  if (FixpipeComm::CheckPeerOutNode(pre_fuze_node, 1) != SUCCESS) {
    FE_LOGD("Node[%s, %s] does not have input1.", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
    return FAILED;
  }
  ge::NodePtr post_fuze_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  FE_CHECK_NOTNULL(post_fuze_node);

  ge::NodePtr fixpipe_node = functpara->GetFixpipeNode();
  FE_CHECK_NOTNULL(fixpipe_node);
  FE_LOGD("Fixpipe node is [%s, %s]", fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());

  // create vector muls host op
  std::string vec_mul_scalar_op_name = fixpipe_node->GetName() + kVectorMulScalar + functpara->GetInputName();
  // Currently, only DT_FLOAT data formats are supported, and the UINT64 data format is additionally supported on 035.
  // If there is a scenario where UINT64 to DT_FLOAT data conversion exists, the accuracy impact is limited.
  ge::OpDescPtr vec_mul_scalar_op_desc = CreateVectorMulScalarOpDesc(vec_mul_scalar_op_name, pre_fuze_node->GetOpDesc(),
                                                                     post_fuze_node->GetOpDesc(), ge::DT_FLOAT);
  FE_CHECK_NOTNULL(vec_mul_scalar_op_desc);
  ge::NodePtr vec_mul_scalar_node = graph.AddNode(vec_mul_scalar_op_desc);
  FE_CHECK_NOTNULL(vec_mul_scalar_node);
  FE_LOGD("Node[%s, %s] has been add to graph.",
          vec_mul_scalar_node->GetName().c_str(), vec_mul_scalar_node->GetType().c_str());

  // add edge for vector_muls_node's inputs
  (void)ge::GraphUtils::AddEdge(pre_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                vec_mul_scalar_node->GetInDataAnchor(0));

  // create set quant scale host op
  std::string quant_scale_op_name = fixpipe_node->GetName() + kSetQuantScale + functpara->GetInputName();
  ge::OpDescPtr quant_scale_op_desc = CreateQuantScaleOpDesc(quant_scale_op_name, pre_fuze_node->GetOpDesc(),
                                                             post_fuze_node->GetOpDesc(),
                                                             vec_mul_scalar_node->GetOpDesc());
  FE_CHECK_NOTNULL(quant_scale_op_desc);
  ge::NodePtr quant_scale_node = graph.AddNode(quant_scale_op_desc);
  FE_CHECK_NOTNULL(quant_scale_node);
  FE_LOGD("Node[%s, %s] has been add to graph.",
          quant_scale_node->GetName().c_str(), quant_scale_node->GetType().c_str());
  fixpipe_node->GetOpDesc()->UpdateInputDesc(static_cast<uint32_t>(functpara->GetParaIndex()),
                                             quant_scale_node->GetOpDesc()->GetOutputDesc(0));

  int input_index = functpara->GetParaIndex();
  (void)ge::GraphUtils::AddEdge(pre_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                quant_scale_node->GetInDataAnchor(0));
  (void)ge::GraphUtils::AddEdge(vec_mul_scalar_node->GetOutDataAnchor(0),
                                quant_scale_node->GetInDataAnchor(1));
  (void)ge::GraphUtils::AddEdge(quant_scale_node->GetOutDataAnchor(0),
                                fixpipe_node->GetInDataAnchor(input_index));
  FE_LOGD("FixPipeAddInputStrategy24 finish adding inputs.");
  return SUCCESS;
}

/**
 * Dequant + PRelu + (Quant)
 */
Status FixPipeAddInputStrategy25::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy25 add inputs begin.");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  ge::NodePtr pre_fuze_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  FE_CHECK_NOTNULL(pre_fuze_node);
  FE_LOGD("Pre fuzed node is [%s, %s]", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
  if (FixpipeComm::CheckPeerOutNode(pre_fuze_node, 1) != SUCCESS) {
    FE_LOGD("Node[%s, %s] does not have input1.", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
    return FAILED;
  }
  ge::NodePtr post_fuze_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  FE_CHECK_NOTNULL(post_fuze_node);
  FE_LOGD("Post fuzed node is [%s, %s]", post_fuze_node->GetName().c_str(), post_fuze_node->GetType().c_str());
  if (FixpipeComm::CheckPeerOutNode(post_fuze_node, 1) != SUCCESS) {
    FE_LOGD("Node[%s, %s] does not have input1.", post_fuze_node->GetName().c_str(), post_fuze_node->GetType().c_str());
    return FAILED;
  }

  ge::NodePtr fixpipe_node = functpara->GetFixpipeNode();
  FE_CHECK_NOTNULL(fixpipe_node);
  FE_LOGD("Fixpipe node is [%s, %s]", fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());

  UpdatePostNodeShape(pre_fuze_node, post_fuze_node);
  // create vector muls host op
  std::string vector_muls_op_name = fixpipe_node->GetName() + "VectorMuls" + functpara->GetInputName();
  ge::OpDescPtr vector_muls_op_desc = CreateVectorMulsOpDesc(vector_muls_op_name, pre_fuze_node->GetOpDesc(),
                                                             post_fuze_node->GetOpDesc());
  FE_CHECK_NOTNULL(vector_muls_op_desc);
  ge::NodePtr vector_muls_node = graph.AddNode(vector_muls_op_desc);
  FE_CHECK_NOTNULL(vector_muls_node);
  FE_LOGD("Node[%s, %s] has been add to graph.",
          vector_muls_node->GetName().c_str(), vector_muls_node->GetType().c_str());

  // add edge for vector_muls_node's inputs
  (void)ge::GraphUtils::AddEdge(pre_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                vector_muls_node->GetInDataAnchor(0));
  (void)ge::GraphUtils::AddEdge(post_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                vector_muls_node->GetInDataAnchor(1));

  std::string quant_scale_op_name = fixpipe_node->GetName() + kSetQuantScale + functpara->GetInputName();
  ge::OpDescPtr quant_scale_op_desc = CreateQuantScaleOpDesc(quant_scale_op_name, pre_fuze_node->GetOpDesc(),
                                                             post_fuze_node->GetOpDesc(),
                                                             vector_muls_node->GetOpDesc());
  FE_CHECK_NOTNULL(quant_scale_op_desc);
  ge::NodePtr quant_scale_node = graph.AddNode(quant_scale_op_desc);
  FE_CHECK_NOTNULL(quant_scale_node);
  FE_LOGD("Node[%s, %s] has been add to graph.",
          quant_scale_node->GetName().c_str(), quant_scale_node->GetType().c_str());
  fixpipe_node->GetOpDesc()->UpdateInputDesc(static_cast<uint32_t>(functpara->GetParaIndex()),
                                             quant_scale_node->GetOpDesc()->GetOutputDesc(0));

  int input_index = functpara->GetParaIndex();
  (void)ge::GraphUtils::AddEdge(pre_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                quant_scale_node->GetInDataAnchor(0));
  (void)ge::GraphUtils::AddEdge(vector_muls_node->GetOutDataAnchor(0),
                                quant_scale_node->GetInDataAnchor(1));
  (void)ge::GraphUtils::AddEdge(quant_scale_node->GetOutDataAnchor(0),
                                fixpipe_node->GetInDataAnchor(input_index));
  FE_LOGD("FixPipeAddInputStrategy25 finish adding inputs.");
  return SUCCESS;
}

void FixPipeAddInputStrategy25::UpdateQuantScaleNodeShape(const ge::NodePtr &quant_scale_node) {
  const ge::GeTensorDescPtr &quant_scale_node_input0_opdesc = quant_scale_node->GetOpDesc()->MutableInputDesc(0);
  const ge::GeTensorDescPtr &quant_scale_node_input1_opdesc = quant_scale_node->GetOpDesc()->MutableInputDesc(1);
  const ge::GeTensorDescPtr &quant_scale_node_output_opdesc = quant_scale_node->GetOpDesc()->MutableOutputDesc(0);
  const ge::GeShape &quant_scale_input0_shape = quant_scale_node_input0_opdesc->MutableShape();
  const ge::GeShape &quant_scale_input1_shape = quant_scale_node_input1_opdesc->MutableShape();
  if (quant_scale_input0_shape == quant_scale_input1_shape) {
    FE_LOGD("Node[%s, %s] x1 shape is same with x2, no need to broadcast.", quant_scale_node->GetName().c_str(),
            quant_scale_node->GetType().c_str());
    return;
  }
  auto broadcast_shape = GetBroadcastShape(quant_scale_input0_shape, quant_scale_input1_shape);
  if (!(quant_scale_input0_shape == broadcast_shape)) {
    FE_LOGD("Broadcast node[%s, %s] output shape from %s to new shape %s.", quant_scale_node->GetName().c_str(),
            quant_scale_node->GetType().c_str(), quant_scale_input0_shape.ToString().c_str(),
            broadcast_shape.ToString().c_str());
    quant_scale_node_output_opdesc->SetShape(broadcast_shape);
  }
}

void FixPipeAddInputStrategy25::UpdatePostNodeShape(const ge::NodePtr &pre_node, const ge::NodePtr &post_node) {
  ge::GeTensorDescPtr pre_tensor_desc = pre_node->GetOpDesc()->MutableInputDesc(1);
  ge::GeTensorDescPtr post_tensor_desc = post_node->GetOpDesc()->MutableInputDesc(1);
  if (pre_tensor_desc->GetFormat() == post_tensor_desc->GetFormat()) {
    FE_LOGD("The format of pre_node's second input is same with post_node's second input.");
    return;
  }
  ge::GeShape pre_shape = pre_tensor_desc->GetOriginShape();
  GetShapeAfterExpandDims(pre_tensor_desc, pre_shape);
  ge::GeShape post_shape = post_tensor_desc->GetOriginShape();
  GetShapeAfterExpandDims(post_tensor_desc, post_shape);
  if (!CanShapeBroadcast(pre_shape, post_shape)) {
    return;
  }
  ge::GeShape new_shape;
  ShapeAndFormat shape_and_format_info = {post_shape, new_shape, post_tensor_desc->GetOriginFormat(),
                                          pre_tensor_desc->GetFormat(), pre_tensor_desc->GetDataType()};
  if (GetShapeAccordingToFormat(shape_and_format_info) != SUCCESS) {
    FE_LOGD("Can not get new shape for node[%s, %s].", post_node->GetNamePtr(), post_node->GetTypePtr());
    return;
  }
  FE_LOGD("New shape for node[%s, %s]'s second input is [%s].",
          post_node->GetNamePtr(), post_node->GetTypePtr(), new_shape.ToString().c_str());
  post_tensor_desc->SetShape(new_shape);
  post_tensor_desc->SetFormat(pre_tensor_desc->GetFormat());

  if (post_node->GetInDataAnchor(1) == nullptr || post_node->GetInDataAnchor(1)->GetPeerOutAnchor() == nullptr ||
      post_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode() == nullptr) {
    return;
  }
  ge::OutDataAnchorPtr peer_out_anchor = post_node->GetInDataAnchor(1)->GetPeerOutAnchor();
  ge::NodePtr peer_node = peer_out_anchor->GetOwnerNode();
  FE_LOGD("Update shape of peer node[%s, %s]'s output[%d] to [%s].",
          peer_node->GetNamePtr(), peer_node->GetTypePtr(), peer_out_anchor->GetIdx(), new_shape.ToString().c_str());
  ge::GeTensorDescPtr peer_out_tensor_desc = peer_node->GetOpDesc()->MutableOutputDesc(peer_out_anchor->GetIdx());
  peer_out_tensor_desc->SetShape(new_shape);
  peer_out_tensor_desc->SetFormat(pre_tensor_desc->GetFormat());
}

/**
 * Dequant + Tanh/Elu/Sigmoid + (Quant)
 * Constant folding operators SetQuantScale are used to calculate offset and M1
 */
Status AddInputStrategyDequntLut::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("AddInputStrategyDequntLut add inputs begin.");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  ge::NodePtr pre_fuze_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  FE_CHECK_NOTNULL(pre_fuze_node);
  FE_LOGD("Pre fuzed node is [%s, %s]", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
  if (FixpipeComm::CheckPeerOutNode(pre_fuze_node, 1) != SUCCESS) {
    FE_LOGD("Node[%s, %s] does not have input1.", pre_fuze_node->GetName().c_str(), pre_fuze_node->GetType().c_str());
    return FAILED;
  }
  ge::NodePtr post_fuze_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  FE_CHECK_NOTNULL(post_fuze_node);
  ge::NodePtr fixpipe_node = functpara->GetFixpipeNode();
  FE_CHECK_NOTNULL(fixpipe_node);
  FE_LOGD("Fixpipe node is [%s, %s]", fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());

  // create set quant scale host op
  std::string quant_scale_op_name = fixpipe_node->GetName() + kSetQuantScale + functpara->GetInputName();
  ge::OpDescPtr quant_scale_op_desc = CreateQuantScaleOpDesc(
      quant_scale_op_name, pre_fuze_node->GetOpDesc(), post_fuze_node->GetOpDesc(), nullptr);
  FE_CHECK_NOTNULL(quant_scale_op_desc);
  ge::NodePtr quant_scale_node = graph.AddNode(quant_scale_op_desc);
  FE_CHECK_NOTNULL(quant_scale_node);
  FE_LOGD("Node[%s, %s] has been add to graph.", quant_scale_node->GetName().c_str(),
          quant_scale_node->GetType().c_str());
  fixpipe_node->GetOpDesc()->UpdateInputDesc(static_cast<uint32_t>(functpara->GetParaIndex()),
                                             quant_scale_node->GetOpDesc()->GetOutputDesc(0));

  int input_index = functpara->GetParaIndex();
  (void)ge::GraphUtils::AddEdge(pre_fuze_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                quant_scale_node->GetInDataAnchor(0));
  (void)ge::GraphUtils::AddEdge(quant_scale_node->GetOutDataAnchor(0), fixpipe_node->GetInDataAnchor(input_index));
  FE_LOGD("AddInputStrategyDequntLut finish adding inputs.");
  return SUCCESS;
}

// prelu+quant
Status FixPipeAddInputStrategy31::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy31 preact prlu+quant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  if (second_node->GetOpDesc()->MutableInputDesc(1) == nullptr) {
    return FAILED;
  }
  float scale = 0.0;
  float offset = 0.0;
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_SCALE, scale);
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_OFFSET, offset);
  CreateAndUpdateVectorMulScalarInput<float>(graph, functpara, match_pass.m_opnodes[functpara->GetSecondIndex()], scale,
                                             new_nodes);
  return SUCCESS;
}

// prelu+dequant/requant
Status FixPipeAddInputStrategy32::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy32 preact prelu+derequant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  CreateAndUpdateVectorMulsInput(graph, functpara, match_pass.m_opnodes[functpara->GetSecondIndex()],
                                 match_pass.m_opnodes[functpara->GetFirstIndex()], new_nodes);
  return SUCCESS;
}

// prelu
Status FixPipeAddInputStrategy33::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy33 preact, prelu");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  CloneVectorInput(graph, match_pass.m_opnodes[functpara->GetFirstIndex()], functpara, new_nodes);
  return SUCCESS;
}

// lrelu+quant
Status FixPipeAddInputStrategy34::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy34 preact lrelu+quant");
  float scale = 0.0;
  float offset = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = GetQuantScaleOffset(match_pass, functpara->GetFirstIndex(), scale, offset);
  if (first_node == nullptr) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  float attr_negative_slope_a = 0.0;
  (void)ge::AttrUtils::GetFloat(second_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
  attr_negative_slope_a *= scale;
  CreateAndUpdateSalarInput<float>(graph, functpara, attr_negative_slope_a, ge::DT_FLOAT, new_nodes);
  return SUCCESS;
}

// lrelu+dequant/requant
Status FixPipeAddInputStrategy35::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy35 preact lrelu+derequant");
  float attr_negative_slope_a = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  (void)ge::AttrUtils::GetFloat(second_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
  CreateAndUpdateVectorMulScalarInput<float>(graph, functpara, match_pass.m_opnodes[functpara->GetFirstIndex()],
                                             attr_negative_slope_a, new_nodes);
  return SUCCESS;
}

// lrlu
Status FixPipeAddInputStrategy36::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy36 preactalone, lrelu");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  if (first_node->GetOpDesc()->MutableOutputDesc(0) == nullptr) {
    return FAILED;
  }
  float attr_negative_slope_a = 0.0;
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
  FE_LOGD("slop_a = %f index = %u op type = %s", attr_negative_slope_a, functpara->GetFirstIndex(),
          first_node->GetType().c_str());
  CreateAndUpdateSalarInput<float>(graph, functpara, attr_negative_slope_a, ge::DT_FLOAT, new_nodes);
  return SUCCESS;
}

// cast + prelu
Status FixPipeAddInputStrategy37::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy37 preact, cast+prelu");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  CloneVectorInput(graph, match_pass.m_opnodes[functpara->GetSecondIndex()], functpara, new_nodes);
  return SUCCESS;
}

// cast + lrlu
Status FixPipeAddInputStrategy38::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy38 preactalone, cast+lrelu");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  if (second_node->GetOpDesc()->MutableOutputDesc(0) == nullptr) {
    return FAILED;
  }
  float attr_negative_slope_a = 0.0;
  (void)ge::AttrUtils::GetFloat(second_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
  CreateAndUpdateSalarInput<float>(graph, functpara, attr_negative_slope_a, ge::DT_FLOAT, new_nodes);
  return SUCCESS;
}

// relu6
Status FixPipeAddInputStrategy41::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy41 clipvalue, relu6");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  auto firstnode_outputdesc = first_node->GetOpDesc()->MutableOutputDesc(0);
  if (firstnode_outputdesc == nullptr) {
    return FAILED;
  }
  ge::DataType dst_datatype = ge::DT_FLOAT16;
  SetClipValue6(graph, functpara, dst_datatype, new_nodes);
  return SUCCESS;
}

// quant + relu6
Status FixPipeAddInputStrategy42::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy42 clipvalue relu6+ quant");
  float scale = 0.0;
  float offset = 0.0;
  auto first_node = GetQuantScaleOffset(match_pass, functpara->GetFirstIndex(), scale, offset);
  if (first_node == nullptr) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  auto secondnode_outputdesc = second_node->GetOpDesc()->MutableOutputDesc(0);
  if (secondnode_outputdesc == nullptr) {
    return FAILED;
  }
  ge::DataType dst_datatype = ge::DT_FLOAT16;
  float value = kRelu6Value * scale + offset;
  uint16_t value_tmp = Fp32ToFp16(value);
  CreateAndUpdateSalarInput<uint16_t>(graph, functpara, value_tmp, dst_datatype, new_nodes);
  return SUCCESS;
}

// relu6+dequant
Status FixPipeAddInputStrategy43::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy43 clipvalue relu6+dequant");
  float offset = 0.0;
  float scale = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  ge::OpDescPtr dequantdesc = first_node->GetOpDesc();
  if (dequantdesc == nullptr) {
    return FAILED;
  }
  auto dequantoutdesc = dequantdesc->MutableOutputDesc(0);
  if (dequantoutdesc == nullptr) {
    return FAILED;
  }
  ge::DataType dst_datatype = ge::DT_FLOAT16;
  if (ge::AttrUtils::GetFloat(dequantdesc, ATTR_OFFSET, offset) &&
      ge::AttrUtils::GetFloat(dequantdesc, ATTR_SCALE, scale)) {
    float value = kRelu6Value * scale + offset;
    uint16_t value_tmp = Fp32ToFp16(value);
    CreateAndUpdateSalarInput<uint16_t>(graph, functpara, value_tmp, dst_datatype, new_nodes);
  } else {
    SetClipValue6(graph, functpara, dst_datatype, new_nodes);
  }
  return SUCCESS;
}

// cast+relu6
Status FixPipeAddInputStrategy44::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy44 clipvalue, cast+relu6");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  auto second_outdesc = second_node->GetOpDesc()->MutableOutputDesc(0);
  if (second_outdesc == nullptr) {
    return 0;
  }
  ge::DataType dst_datatype = ge::DT_FLOAT16;
  SetClipValue6(graph, functpara, dst_datatype, new_nodes);
  return SUCCESS;
}

// quant
Status FixPipeAddInputStrategy51::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy51 post quant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    FE_LOGW("First node index[%u] is invalid for size of matched nodes is [%zu].",
            functpara->GetFirstIndex(), match_pass.m_opnodes.size());
    return FAILED;
  }
  ge::NodePtr first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  Status ret = CreateScalarInputNode(graph, functpara, first_node, kInputStrategy51);
  FE_LOGD("Finish FixPipeAddInputStrategy51 post quant, ret is [%u].", ret);
  return ret;
}

// tanh/elh/sigmoid  + quant
Status FixPipeAddInputStrategy52::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategy52 post quant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    FE_LOGW("First node index[%u] is invalid for size of matched nodes is [%zu].",
            functpara->GetFirstIndex(), match_pass.m_opnodes.size());
    return FAILED;
  }
  ge::NodePtr first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  FE_CHECK_NOTNULL(first_node);
  auto in_nodes = first_node->GetInDataNodes();
  if (in_nodes.empty() || kLutOpTypeSet.count(in_nodes.at(0)->GetType()) == 0) {
    return SUCCESS;
  }
  Status ret = CreateScalarInputNode(graph, functpara, first_node, kInputStrategy52);
  FE_LOGD("Finish FixPipeAddInputStrategy52 post quant, ret is [%u].", ret);
  return ret;
}

// prelu+quant
Status FixPipeAddInputStrategy61::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy61 postact prlu+quant");
  float scale = 0.0;
  float offset = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  (void)ge::AttrUtils::GetFloat(second_node->GetOpDesc(), ATTR_SCALE, scale);
  (void)ge::AttrUtils::GetFloat(second_node->GetOpDesc(), ATTR_OFFSET, offset);
  CreateAndUpdateVectorMulScalarInput<float>(graph, functpara, match_pass.m_opnodes[functpara->GetFirstIndex()], scale,
                                             new_nodes);
  return SUCCESS;
}

// prelu
Status FixPipeAddInputStrategy62::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy62 postactalone, prelu");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  CloneVectorInput(graph, match_pass.m_opnodes[functpara->GetFirstIndex()], functpara, new_nodes);
  return SUCCESS;
}

// lrelu+quant
Status FixPipeAddInputStrategy63::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy63 postact lrelu+quant");
  float scale = 0.0;
  float offset = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex()) ||
      !FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  auto second_node = GetQuantScaleOffset(match_pass, functpara->GetSecondIndex(), scale, offset);
  if (second_node == nullptr) {
    return FAILED;
  }
  float attr_negative_slope_a = 0.0;
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
  attr_negative_slope_a *= scale;
  CreateAndUpdateSalarInput<float>(graph, functpara, attr_negative_slope_a, ge::DT_FLOAT, new_nodes);
  return SUCCESS;
}

// lrelu
Status FixPipeAddInputStrategy64::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy64 postactalone, lrelu");
  float attr_negative_slope_a = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
  CreateAndUpdateSalarInput<float>(graph, functpara, attr_negative_slope_a, ge::DT_FLOAT, new_nodes);
  return SUCCESS;
}

// relu6
Status FixPipeAddInputStrategy71::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy71 clip1value, relu6");
  return DoWithClipReluInputWithSingleRelu6(graph, match_pass, functpara, new_nodes);
}

// relu6+quant
Status FixPipeAddInputStrategy72::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy72 clip1value relu6 + quant");
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetSecondIndex())) {
    return FAILED;
  }
  auto second_node = match_pass.m_opnodes[functpara->GetSecondIndex()].GetNode();
  if (second_node == nullptr) {
    return FAILED;
  }
  auto secondnode_outputdesc = second_node->GetOpDesc()->MutableOutputDesc(0);
  if (secondnode_outputdesc == nullptr) {
    return FAILED;
  }
  ge::DataType dst_datatype = secondnode_outputdesc->GetDataType();
  SetClipValue6(graph, functpara, dst_datatype, new_nodes);
  return SUCCESS;
}

// eltwise
Status FixPipeAddInputStrategy81::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy81 eltwise scale");
  float scale_tmp = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_SCALE, scale_tmp);
  fe::fp16_t insert_value(scale_tmp);
  CreateAndUpdateSalarInput<fe::fp16_t>(graph, functpara, insert_value, ge::DT_FLOAT16, new_nodes);
  return SUCCESS;
}

// eltwise
Status FixPipeAddInputStrategy91::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                             const FixPipeFunctionParamPtr &functpara,
                                             std::vector<ge::NodePtr> &new_nodes) const {
  FE_LOGD("FixPipeAddInputStrategy91 eltwise offset");
  float offset_a = 0.0;
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes, functpara->GetFirstIndex())) {
    return FAILED;
  }
  auto first_node = match_pass.m_opnodes[functpara->GetFirstIndex()].GetNode();
  if (first_node == nullptr) {
    return FAILED;
  }
  (void)ge::AttrUtils::GetFloat(first_node->GetOpDesc(), ATTR_OFFSET, offset_a);
  offset_a = offset_a > 128 ? 128 : offset_a;
  offset_a = offset_a < -127 ? -127 : offset_a;
  fe::fp16_t revert_offset(-offset_a);
  if (functpara->GetDataType() == ge::DT_INT8 ||
      functpara->GetDataType() == ge::DT_INT4) {
    CreateAndUpdateSalarInput<fe::fp16_t>(graph, functpara, revert_offset, ge::DT_FLOAT16, new_nodes);
  } else {
    CreateAndUpdateSalarInput<float>(graph, functpara, offset_a, ge::DT_FLOAT, new_nodes);
  }
  return SUCCESS;
}

Status FixPipeAddInputStrategyDefault::DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                                  const FixPipeFunctionParamPtr &functpara,
                                                  std::vector<ge::NodePtr> &new_nodes) const {
  (void)graph;
  (void)match_pass;
  (void)functpara;
  (void)new_nodes;
  FE_LOGD("FixPipeAddInputStrategyDefault");
  return SUCCESS;
}
}  // namespace fe
