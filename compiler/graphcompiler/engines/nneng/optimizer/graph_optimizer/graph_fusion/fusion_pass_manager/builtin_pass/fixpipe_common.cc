/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fixpipe_common.h"
#include <map>
#include <queue>
#include <sstream>
#include <stack>
#include <string>
#include <unordered_set>
#include <vector>
#include "common/configuration.h"
#include "common/fe_fp16_t.h"
#include "common/aicore_util_constants.h"
#include "common/fe_log.h"
#include "common/op_info_common.h"
#include "common/platform_utils.h"
#include "platform/platform_info.h"
#include "graph/anchor.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/node.h"
#include "graph/op_desc.h"
#include "graph/range_vistor.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"
namespace fe {
using std::queue;
using std::set;
using std::unordered_set;
namespace {
const std::string kFixpipeConfigKey = "Intrinsic_fix_pipe_";
const std::string kUnitListName = "unit_list";
const std::string kFuncList = "_func_list";
const std::string kDependUnits = "_depend_unit";
const std::string kClipRelu = "clip_relu";
constexpr char const *kCast = "Cast";
constexpr char const *kRelu = "Relu";
constexpr char const *kRelu6 = "Relu6";
constexpr char const *kTransData = "TransData";
constexpr uint32_t kMaxConfigMatchSize = 5;
constexpr uint32_t kTranConfigIndex = 3;
constexpr uint32_t kTranConfigSecondIndex = 4;
}
const std::string kPatternConv = "conv_pattern";
const std::string kPatternRelu = "relu_pattern";
const std::string kPatternQuant = "quant_pattern";
const std::string kConv2DBackpropInputD = "Conv2DBackpropInputD";
const std::string kConv2DBackpropFilterD = "Conv2DBackpropFilterD";
const std::string kConv3D = "Conv3D";
const std::string kConv3DBackpropInputD = "Conv3DBackpropInputD";
const std::string kConv3DTransposeD = "Conv3DTransposeD";
const std::string kDepthwiseConv2D = "DepthwiseConv2D";
const std::string kMatMul = "MatMul";
const std::string kMatMulV2 = "MatMulV2";
const std::string kBatchMatMulV2 = "BatchMatMulV2";
const std::string kDepthwiseConv2DBackpropFilterD = "DepthwiseConv2DBackpropFilterD";
const std::string kDepthwiseConv2DBackpropInputD = "DepthwiseConv2DBackpropInputD";
const std::string kMerge = "Merge";
const std::string kAscendDequant = "AscendDequant";
const std::string kAscendQuant = "AscendQuant";
const std::string kAscendAntiQuant = "AscendAntiQuant";
const std::string kAdd = "Add";
const std::string kSub = "Sub";
const std::string kLeakyRelu = "LeakyRelu";
const std::string kPRelu = "PRelu";
const std::string kSigmoid = "Sigmoid";
const std::string kElu = "Elu";
const std::string kTanh = "Tanh";
const std::string kFixPipe = "FixPipe";
const std::string kFusionOpList = "fusion_op_list";
const std::string kUnitList = "unit_list";
const std::string kEltwiseMode = "eltwise_mode";
const std::string kCubeUnit = "CUBE_UNIT";
const std::string kRreConv = "pre_conv";
const std::string kRreAct = "pre_act";
const std::string kPostEltwise = "post_eltwise";
const std::string kPostAct = "post_act";
const std::string kPostQuant = "post_quant";
const std::string kPostTransform = "post_transform";
const std::string kAttrScale = "scalarattr";
const std::string kAttrNeedJudgeDtype = "_need_judge_dtype";
const std::string kAttrEltwiseMode = "mode";
const std::string kAttrFakeCubeNode = "_fake_cube_node";
const size_t kFixpipeNodeLimited = 2;
const size_t kPassMinSize = 2;
const uint32_t kPassFlag = 2;
const uint32_t kMaxDepth = 7;
const uint32_t kEltMaxDepth = 3;
const float kRelu6Value = 6.0;
const std::vector<std::string> kSupportFixpipeCubeTypeVec = {kDepthwiseConv2D,
                                                             CONV2D,
                                                             kConv3D,
                                                             kMatMul,
                                                             kMatMulV2,
                                                             kConv2DBackpropInputD,
                                                             DECONVOLUTION,
                                                             kConv2DTransposeD,
                                                             kConv2DTranspose,
                                                             kConv2DBackpropFilterD,
                                                             kConv3DTransposeD,
                                                             kConv3DBackpropInputD,
                                                             kBatchMatMul,
                                                             kBatchMatMulV2,
                                                             kFullyConnection,
                                                             kDepthwiseConv2DBackpropFilterD,
                                                             kDepthwiseConv2DBackpropInputD,
                                                             kMerge};
const std::unordered_set<std::string> kSupportMultipleOutputCubeSet = {CONV2D,
                                                                       kDepthwiseConv2D};
const std::unordered_set<std::string> kMatMulSet = {kMatMul,
                                                    kMatMulV2,
                                                    kBatchMatMul,
                                                    kBatchMatMulV2};
const std::unordered_set<std::string> kAtomicWriteCubeSet = {kConv2DBackpropFilterD,
                                                             kDepthwiseConv2DBackpropFilterD};
const std::unordered_set<std::string> kCandidateReluTypes = {kPRelu,
                                                             RELU6,
                                                             LEAKY_RELU,
                                                             RELU};
const std::unordered_set<ge::Format> kMatmulNotSupportFixpipeFormatSet = {ge::FORMAT_ND,
                                                                          ge::FORMAT_NCHW,
                                                                          ge::FORMAT_NHWC,
                                                                          ge::FORMAT_HWCN,
                                                                          ge::FORMAT_NCDHW};
const std::unordered_set<std::string> CUBE_ABLE_COMPRESS_SET = {CONV2D,
                                                                kMatMulV2,
                                                                kFullyConnection,
                                                                kConv2DTransposeD};
const std::map<std::string, std::string> kFixpipeInstruction2OpTypeMap{{"requant", kAscendRequant},
                                                                       {"quant", kAscendQuant},
                                                                       {"dequant", kAscendDequant},
                                                                       {"cast", kCast},
                                                                       {"add", kAdd},
                                                                       {"nz2nd", kTransData},
                                                                       {"anti_sub", kAscendAntiQuant},
                                                                       {"anti_add", kAscendAntiQuant},
                                                                       {"sub", kSub},
                                                                       {"normal_relu", kRelu},
                                                                       {"scalar_relu", kLeakyRelu},
                                                                       {"vector_relu", kPRelu},
                                                                       {"clip_relu", kRelu6},
                                                                       {"sigmoid", kSigmoid},
                                                                       {"elu", kElu},
                                                                       {"tanh", kTanh}};
const std::array<FixpipeAbilityAttr,
    static_cast<size_t>(FixpipeAbilityType::FixpipeAbilityTypeBottom)> kFixpipeAbilityAttrs {
        kSupportPostEltwiseBroadcast, kSupportMultipleOutput, kUseGmAtomicAdd, kNodeCantAccess
};

FixPipeUnit::~FixPipeUnit() {
  dependunits_.clear();
  dependunitsindex_.clear();
  opnodes_.clear();
}

FixPipeNodeInfo::~FixPipeNodeInfo() {
  node_tofixpipelist_.clear();
}

ge::DataType FixpipeComm::TranFerString(const std::string &configstr) {
  if (configstr == "s4") {
    return ge::DT_INT4;
  } else if (configstr == "s8") {
    return ge::DT_INT8;
  } else if (configstr == "s16") {
    return ge::DT_INT16;
  } else if (configstr == "s32") {
    return ge::DT_INT32;
  } else if (configstr == "s64") {
    return ge::DT_INT64;
  } else if (configstr == "u8") {
    return ge::DT_UINT8;
  } else if (configstr == "u16") {
    return ge::DT_UINT16;
  } else if (configstr == "u32") {
    return ge::DT_UINT32;
  } else if (configstr == "u64") {
    return ge::DT_UINT64;
  } else if (configstr == "f16") {
    return ge::DT_FLOAT16;
  } else if (configstr == "bf16") {
    return ge::DT_BF16;
  } else if (configstr == "f32") {
    return ge::DT_FLOAT;
  }
  return ge::DT_UNDEFINED;
}

CONFIGDTYPE FixpipeComm::TransFerConfig2Dtype(const std::string &configstr) {
  CONFIGDTYPE ret;
  ret.has_output_dtype = false;
  ret.input_dtype = ge::DT_UNDEFINED;
  ret.output_dtype = ge::DT_UNDEFINED;
  if (configstr.size() >= kMaxConfigMatchSize) {
    std::string tmpsubstr = configstr.substr(0, kTranConfigIndex);
    if (tmpsubstr == "f32" || tmpsubstr == "f16" || tmpsubstr == "s32") {
      if (configstr.at(kTranConfigIndex) == '2') {
        std::string secondstr = configstr.substr(kTranConfigSecondIndex);
        ret.has_output_dtype = true;
        ret.input_dtype = TranFerString(tmpsubstr);
        ret.output_dtype = TranFerString(secondstr);
      } else {
        ret.input_dtype = TranFerString(tmpsubstr);
      }
    }
  } else {
    ret.input_dtype = TranFerString(configstr);
  }
  return ret;
}

bool FixpipeComm::ReadPlatFormConfig(const bool &skip_trans, std::vector<std::string> &unit_list,
    std::map<std::string, std::vector<std::string>> &depends_list,
    std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> &fixpipe_map) {
  PlatFormInfos platform_infos;
  OptionalInfos optional_infos;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos, optional_infos) != SUCCESS) {
    FE_LOGW("Fail to get platform info without soc version.");
    return false;
  }
  // inputmap first key is startwith "Intrinsic_fix_pipe_" second fixpipe config value
  std::map<std::string, std::vector<std::string>> input_map = optional_infos.GetFixPipeDtypeMap();
  for (auto &iter : input_map[kFixpipeConfigKey + kUnitListName]) {
    if (skip_trans && iter == kPostTransform) {
      continue;
    }
    std::vector<std::string> &oplist = input_map[kFixpipeConfigKey + iter + kFuncList];
    std::map<std::string, std::vector<CONFIGDTYPE>> outputinnermap;
    for (auto &opname : oplist) {
      if (opname == kClipRelu) {
        std::string satuate_mode;
        ge::graphStatus status = ge::GetContext().GetOption("ge.satuateMode", satuate_mode);
        FE_LOGD("The option value[ge.satuateMode] in ge context is %s.", satuate_mode.c_str());
        if (status == ge::GRAPH_SUCCESS && satuate_mode == kInfNan) {
          continue;
        }
      }
      std::string outstring;
      auto item = kFixpipeInstruction2OpTypeMap.find(opname);
      if (item != kFixpipeInstruction2OpTypeMap.end()) {
        outstring = item->second;
      }
      vector<std::string> &dtypelist = input_map[kFixpipeConfigKey + iter + "_" + opname];
      std::vector<CONFIGDTYPE> outputsinner;
      for (auto &dtype : dtypelist) {
        CONFIGDTYPE dtypestr = TransFerConfig2Dtype(dtype);
        outputsinner.push_back(dtypestr);
      }
      outputinnermap.emplace(make_pair(outstring, outputsinner));
    }
    std::vector<std::string> &depends_units = input_map[kFixpipeConfigKey + iter + kDependUnits];
    depends_list.emplace(make_pair(iter, depends_units));
    fixpipe_map.emplace(make_pair(iter, outputinnermap));
    unit_list.push_back(iter);
  }
  return true;
}

Status FixpipeComm::CheckPeerOutNode(const ge::NodePtr &vectornode, const uint32_t &input_index) {
  FE_LOGD("name = %s type = %s index = %d", vectornode->GetName().c_str(), vectornode->GetType().c_str(), input_index);
  if (vectornode->GetOpDesc()->MutableInputDesc(input_index) == nullptr) {
    FE_LOGD("MutableInputDesc() = null");
    return FAILED;
  }
  if (vectornode->GetInDataAnchor(input_index) == nullptr) {
    FE_LOGD("GetInDataAnchor() = null");
    return FAILED;
  }
  if (vectornode->GetInDataAnchor(input_index)->GetPeerOutAnchor() == nullptr) {
    FE_LOGD("GetPeerOutAnchor() = null");
    return FAILED;
  }
  if (vectornode->GetInDataAnchor(input_index)->GetPeerOutAnchor()->GetOwnerNode() == nullptr) {
    FE_LOGD("GetOwnerNode() = null");
    return FAILED;
  }
  return SUCCESS;
}

ge::NodePtr FixpipeComm::GetConstNode(const ge::NodePtr &vectornode, uint32_t &depth) {
  if (vectornode == nullptr) {
    return nullptr;
  }
  FE_LOGD("name = %s type = %s depth = %d", vectornode->GetName().c_str(), vectornode->GetType().c_str(), depth);
  if (depth >= kMaxDepth) {
    return nullptr;
  }
  if (vectornode->GetType() == CONSTANT) {
    FE_LOGD("name = %s type = %s is constant", vectornode->GetName().c_str(), vectornode->GetType().c_str());
    return vectornode;
  } else {
    if (CheckPeerOutNode(vectornode, 0) == SUCCESS) {
      depth++;
      auto node = vectornode->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
      FE_LOGD("name = %s type = %s depth = %d", node->GetName().c_str(), node->GetType().c_str(), depth);
      return GetConstNode(node, depth);
    }
    return nullptr;
  }
}

ge::NodePtr FixpipeComm::GetConstNode(const ge::NodePtr &vectornode) {
  if (CheckPeerOutNode(vectornode, 1) != SUCCESS) {
    return nullptr;
  }
  auto input_node = vectornode->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (input_node->GetType() == CONSTANT) {
    return input_node;
  }
  uint32_t depth = 0;
  return GetConstNode(input_node, depth);
}

template <typename T>
bool FixpipeComm::JudgedataImpl(uint8_t *data, const size_t &data_size) {
  T *shape_data = const_cast<T *>(reinterpret_cast<const T *>(data));
  for (size_t i = 0; i < static_cast<size_t>(data_size / sizeof(T)); i++) {
    if (shape_data[i] < 0) {
      FE_LOGD("shape_data = %f", static_cast<float>(shape_data[i]));
      return false;
    }
  }
  return true;
}

bool FixpipeComm::JudegedataUInt64(uint8_t *data, const size_t &data_size) {
  uint64_t *shape_data = const_cast<uint64_t *>(reinterpret_cast<const uint64_t *>(data));
  for (size_t i = 0; i < static_cast<size_t>(data_size / sizeof(uint64_t)); i++) {
    uint32_t scale_deq = GET_DEQUANT_SCALE_DEQ(shape_data[i]);
    float scale = 0;
    if (memcpy_s(&scale, sizeof(scale), &scale_deq, sizeof(uint32_t)) != 0) {
      return false;
    }
    if (scale < 0) {
      return false;
    }
  }
  return true;
}

bool FixpipeComm::JudgedataFp16(uint8_t *data, const size_t &data_size) {
  fe::fp16_t *shape_data = const_cast<fe::fp16_t *>(reinterpret_cast<const fe::fp16_t *>(data));
  for (size_t i = 0; i < (data_size / sizeof(int16_t)); i++) {
    if (shape_data[i].ToInt16() < 0) {
      return false;
    }
  }
  return true;
}

bool FixpipeComm::Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type) {
  if (data == nullptr || data_size == 0) {
    return false;
  }
  if (data_type == ge::DT_UINT64) {
    return JudegedataUInt64(data, data_size);
  } else if (data_type == ge::DT_FLOAT16) {
    return JudgedataFp16(data, data_size);
  } else {
    switch (data_type) {
      case ge::DT_INT32:
        return JudgedataImpl<int32_t>(data, data_size);
      case ge::DT_FLOAT:
        return JudgedataImpl<float>(data, data_size);
      case ge::DT_DOUBLE:
        return JudgedataImpl<double>(data, data_size);
      case ge::DT_INT8:
        return JudgedataImpl<int8_t>(data, data_size);
      case ge::DT_INT16:
        return JudgedataImpl<int16_t>(data, data_size);
      case ge::DT_BOOL:
        return JudgedataImpl<int8_t>(data, data_size);
      case ge::DT_UINT8:
      case ge::DT_UINT16:
      case ge::DT_UINT32:
        return true;
      default:
        return false;
    }
  }
}

bool FixpipeComm::CheckConstValueData(const ge::NodePtr &vectornode) {
  auto const_node = GetConstNode(vectornode);
  if (const_node == nullptr) {
    FE_LOGD("Node[%s, %s] does not have const input.", vectornode->GetName().c_str(), vectornode->GetType().c_str());
    return false;
  }
  ge::GeTensorDescPtr cur_tensor_desc = const_node->GetOpDesc()->MutableOutputDesc(0);
  ge::GeTensorPtr weight_value = nullptr;
  FE_MAKE_SHARED(weight_value = std::make_shared<ge::GeTensor>(), return false);
  (void)ge::AttrUtils::MutableTensor(const_node->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_value);
  auto datatype = cur_tensor_desc->GetDataType();
  FE_LOGD("datatype = %d", static_cast<uint32_t>(datatype));
  return Judgedata(const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(weight_value->GetData().data())),
                   weight_value->GetData().size(), datatype);
}

bool FixpipeComm::CheckIsInVector(const std::vector<FixPipeNodeInfo> &m_opnodes, const uint32_t &index) {
  if (m_opnodes.size() == 0) {
    return false;
  }
  if (index <= (m_opnodes.size() - 1)) {
    return true;
  }
  return false;
}

ge::NodePtr FixpipeComm::GetMergeNodeByCube(const ge::NodePtr &node_ptr) {
  ge::NodePtr merge_node = GetMergeNode(node_ptr);
  if (merge_node == nullptr) {
    return nullptr;
  }
  if (!CheckMergeInput(merge_node)) {
    return nullptr;
  }
  return merge_node;
}

ge::NodePtr FixpipeComm::GetMergeNode(const ge::NodePtr &node_ptr) {
  for (auto &out_node : node_ptr->GetOutDataNodes()) {
    if (out_node->GetType() == kMerge) {
      return out_node;
    }
  }
  return nullptr;
}

bool FixpipeComm::CheckMergeInput(const ge::NodePtr &merge_node) {
  if (CheckPeerOutNode(merge_node, 0) != SUCCESS) {
    FE_LOGD("name = %s type = %s hast input 0node ", merge_node->GetName().c_str(), merge_node->GetType().c_str());
    return false;
  }
  if (CheckPeerOutNode(merge_node, 1) != SUCCESS) {
    FE_LOGD("name = %s type = %s hast input 1 node", merge_node->GetName().c_str(), merge_node->GetType().c_str());
    return false;
  }
  ge::NodePtr inputnode0 = merge_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
  ge::NodePtr inputnode1 = merge_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (CUBE_ABLE_COMPRESS_SET.count(inputnode0->GetType()) == 0 &&
      kCubeCompressOpList.count(inputnode0->GetType()) == 0) {
    return false;
  }
  if (CUBE_ABLE_COMPRESS_SET.count(inputnode1->GetType()) == 0 &&
      kCubeCompressOpList.count(inputnode1->GetType()) == 0) {
    return false;
  }
  FE_LOGD("GetFixpipeCubeType cube canbe replace name = %s type = %s",
          merge_node->GetName().c_str(), merge_node->GetType().c_str());
  return true;
}

FixpipeCubeType FixpipeComm::GetFixpipeCubeType(const ge::NodePtr &node_ptr) {
  bool fake_cube = false;
  (void)ge::AttrUtils::GetBool(node_ptr->GetOpDesc(), kAttrFakeCubeNode, fake_cube);
  if (fake_cube) {
    return FixpipeCubeType::Cube;
  }
  auto iter = std::find(kSupportFixpipeCubeTypeVec.begin(), kSupportFixpipeCubeTypeVec.end(), node_ptr->GetType());
  if (iter == kSupportFixpipeCubeTypeVec.end()) {
    FE_LOGD("GetFixpipeCubeType isn't node name = %s type = %s", node_ptr->GetName().c_str(), node_ptr->GetType().c_str());
    return FixpipeCubeType::NotCube;;
  }
  auto merge_node = GetMergeNodeByCube(node_ptr);
  if (merge_node == nullptr) {
    return FixpipeCubeType::Cube;
  }
  return FixpipeCubeType::CubeMerge;
}

bool FixpipeComm::IsEltwiseNode(const ge::NodePtr &node) {
  const std::string op_type = node->GetType();
  if (op_type == ELTWISE || op_type == kAdd || op_type == kSub) {
    return true;
  }
  return false;
}

bool FixpipeComm::CheckCycle(const ge::NodePtr &cur_node, const ge::Node::Vistor<ge::NodePtr> &all_nodes,
                const std::shared_ptr<fe::FusionCycleDetector> &cycle_detector) {
  for (auto &node : all_nodes) {
    if (node == cur_node) {
      continue;
    } else {
      if (cycle_detector->IsConnected(node, cur_node)) {
        return true;
      }
    }
  }
  return false;
}

bool FixpipeComm::CheckEltwiseCycleExist(const ge::NodePtr &cur_node,
                            const std::shared_ptr<fe::FusionCycleDetector> &cycle_detector) {
  if (cur_node->GetOutDataNodesSize() > 1) {
    if (!PlatformUtils::Instance().IsFixpipeSupportMultiOutput()) {
      return true;
    }
    const auto &out_nodes = cur_node->GetOutDataNodes();
    for (auto &out_node : out_nodes) {
      if (IsEltwiseNode(out_node) && CheckCycle(out_node, out_nodes, cycle_detector)) {
        return true;
      }
    }
  }
  return false;
}

void FixpipeComm::SetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type) {
  FixpipeAbilityAttr fixpipe_ability_attr = kNoFixpipeAbility;
  (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, fixpipe_ability_attr);
  fixpipe_ability_attr = fixpipe_ability_attr | kFixpipeAbilityAttrs[static_cast<size_t>(fixpipe_ability_type)];
  (void)ge::AttrUtils::SetInt(op_desc, kSupportFixPipeAbility, fixpipe_ability_attr);
}

void FixpipeComm::UnSetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc,
                                          const FixpipeAbilityType &fixpipe_ability_type) {
  FixpipeAbilityAttr fixpipe_ability_attr = kNoFixpipeAbility;
  (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, fixpipe_ability_attr);
  fixpipe_ability_attr = fixpipe_ability_attr & (~(1 << static_cast<size_t>(fixpipe_ability_type)));
  (void)ge::AttrUtils::SetInt(op_desc, kSupportFixPipeAbility, fixpipe_ability_attr);
}

bool FixpipeComm::CheckFixpipeAbilityAttr(const ge::OpDescPtr &op_desc,
                                          const FixpipeAbilityType &fixpipe_ability_type) {
  FixpipeAbilityAttr fixpipe_ability_attr = kNoFixpipeAbility;
  (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, fixpipe_ability_attr);
  return ((fixpipe_ability_attr >> static_cast<size_t>(fixpipe_ability_type)) & 1) == 1;
}

bool FixpipeComm::RemoveAnchor(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (outputanchor->IsLinkedWith(inputanchor)) {
    ge::GraphUtils::RemoveEdge(outputanchor, inputanchor);
    return true;
  }
  return false;
}

bool FixpipeComm::HasEdge(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (outputanchor->IsLinkedWith(inputanchor)) {
    return true;
  }
  return false;
}

bool FixpipeComm::AddEdges(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor,
                           const ge::NodePtr output, const ge::NodePtr input) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (ge::GraphUtils::AddEdge(outputanchor, inputanchor) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][AddEdges] Fail to add data edge between src node[%s] and dst node[%s].",
                    output->GetName().c_str(), input->GetName().c_str());
    return false;
  }
  return true;
}
}  // namespace fe
