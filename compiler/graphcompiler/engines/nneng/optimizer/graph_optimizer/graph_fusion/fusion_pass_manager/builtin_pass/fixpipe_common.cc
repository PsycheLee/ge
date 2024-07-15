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
const std::string PATTERN_CONV = "conv_pattern";
const std::string PATTERN_RELU = "relu_pattern";
const std::string PATTERN_QUANT = "quant_pattern";
const std::string SOCINFO = "SoCInfo";
const std::string CONV2D_BACKPROPINPUTD = "Conv2DBackpropInputD";
const std::string CONV2D_BACKPROPINPUT = "Conv2DBackpropInput";
const std::string CONV2D_TRANSPOSED = "Conv2DTransposeD";
const std::string CONV2D_TRANSPOSE = "Conv2DTranspose";
const std::string CONV2D_BACKPROPFILTERD = "Conv2DBackpropFilterD";
const std::string MATMUL = "MatMul";
const std::string MATMULV2 = "MatMulV2";
const std::string CONV3D = "Conv3D";
const std::string BATCH_MATMUL = "BatchMatMul";
const std::string BATCH_MATMULV2 = "BatchMatMulV2";
const std::string FULLYCONNECTION = "FullyConnection";
const std::string DEPTHWISECONV2DBACKPROPFILTERD = "DepthwiseConv2DBackpropFilterD";
const std::string DEPTHWISECONV2DBACKPROPINPUTD = "DepthwiseConv2DBackpropInputD";
const std::string CONV3D_BACKPROPINPUTD = "Conv3DBackpropInputD";
const std::string CONV3D_BACKPROPFILTERD = "Conv3DBackpropFilterD";
const std::string CONV3D_TRANSPOSED = "Conv3DTransposeD";
const std::string CONV3D_BACKPROPINPUT = "Conv3DBackpropInput";
const std::string CONV3D_TRANSPOSE = "Conv3DTranspose";
const std::string DEPTHWISE_CONV2D = "DepthwiseConv2D";
const std::string MERGE = "Merge";
const std::string ASCENDREQUANT = "AscendRequant";
const std::string ASCENDREQUANTS16 = "AscendRequantS16";
const std::string DEQUANTIZE = "Dequantize";
const std::string ASCENDDEQUANT = "AscendDequant";
const std::string ASCENDDEQUANT16 = "AscendDequantS16";
const std::string ASCENDQUANT = "AscendQuant";
const std::string QUANTIZE = "Quantize";
const std::string ASCENDANTIQUANT = "AscendAntiQuant";
const std::string ADD = "Add";
const std::string ADDV2 = "AddV2";
const std::string ADDN = "AddN";
const std::string SUB = "Sub";
const std::string RELUGRAD = "ReluGrad";
const std::string RELUGRADV2 = "ReluGradV2";
const std::string RELUV2 = "ReluV2";
const std::string RELU6D = "Relu6D";
const std::string LEAKYRELU = "LeakyRelu";
const std::string PRELU = "PRelu";
const std::string FIXPIPE = "FixPipe";
const std::string FUSIONOPLIST = "fusion_op_list";
const std::string ACTIVATIEUNIT = "unit_list";
const std::string ELTWISE_MODE = "eltwise_mode";
const std::string CUBEUNIT = "CUBE_UNIT";
const std::string PRECONVUNIT = "pre_conv";
const std::string PREACTUNIT = "pre_act";
const std::string POSTELTWISEUNIT = "post_eltwise";
const std::string POSTACTUNIT = "post_act";
const std::string POSTQUANTUNIT = "post_quant";
const std::string POSTTRANSFORMUNIT = "post_transform";
const std::string X1INPUTNAME = "x1";
const std::string X2INPUTNAME = "x2";
const std::string YOUTPUTNAME = "y";
const std::string QUANTSCALE0INPUT = "quant_scale_0";
const std::string RELUWEIGHT0INPUT = "relu_weight_0";
const std::string CLIPVALUE0INPUT = "clip_value_0";
const std::string QUANTSCALE1INPUT = "quant_scale_1";
const std::string RELUWEIGHT1INPUT = "relu_weight_1";
const std::string CLIPVALUE1INPUT = "clip_value_1";
const std::string ANTIQUANTSACALEINPUT = "anti_quant_scale";
const std::string ANTIQUANTOFFSETINPUT = "anti_quant_offset";
const std::string ATTR_SCALA = "scalarattr";
const std::string ATTR_NEEDJUDGE_DTYPE = "_need_judge_dtype";
const std::string ATTR_ELTWISEMODE = "mode";
const std::string kAttrFakeCubeNode = "_fake_cube_node";
const std::string SIGMOID = "Sigmoid";
const std::string ELU = "Elu";
const std::string TANH = "Tanh";
static constexpr char const *CASTNEW = "Cast";
static constexpr char const *RELUNEW = "Relu";
static constexpr char const *RELU6NEW = "Relu6";
static constexpr char const *TRANSDATANEW = "TransData";
std::unordered_set<std::string> kCandidateReluTypes = {PRELU, RELU6, LEAKY_RELU, RELU};
std::mutex mutex_;
std::vector<std::string> CUBE_OP_TYPE_VEC = {DEPTHWISE_CONV2D,
                                             kConv2DCompress,
                                             CONV2D,
                                             CONV3D,
                                             MATMUL,
                                             MATMULV2,
                                             CONV2D_BACKPROPINPUTD,
                                             DECONVOLUTION,
                                             CONV2D_TRANSPOSED,
                                             CONV2D_TRANSPOSE,
                                             CONV2D_BACKPROPFILTERD,
                                             CONV3D_TRANSPOSED,
                                             CONV3D_BACKPROPINPUTD,
                                             BATCH_MATMUL,
                                             BATCH_MATMULV2,
                                             FULLYCONNECTION,
                                             DEPTHWISECONV2DBACKPROPFILTERD,
                                             DEPTHWISECONV2DBACKPROPINPUTD,
                                             kFullyConnectionCompress,
                                             kMatMulV2Compress,
                                             kConv2DTransposeDCompress,
                                             MERGE};
const std::map<std::string, std::string> INSTRUCNAME2FIXPIPENAME{{"requant", ASCENDREQUANT},
                                                                 {"quant", ASCENDQUANT},
                                                                 {"dequant", ASCENDDEQUANT},
                                                                 {"cast", CASTNEW},
                                                                 {"add", ADD},
                                                                 {"nz2nd", TRANSDATANEW},
                                                                 {"anti_sub", ASCENDANTIQUANT},
                                                                 {"anti_add", ASCENDANTIQUANT},
                                                                 {"sub", SUB},
                                                                 {"normal_relu", RELUNEW},
                                                                 {"scalar_relu", LEAKYRELU},
                                                                 {"vector_relu", PRELU},
                                                                 {"clip_relu", RELU6NEW},
                                                                 {"sigmoid", SIGMOID},
                                                                 {"elu", ELU},
                                                                 {"tanh", TANH}};
const std::unordered_set<std::string> MATMUL_LIST = {MATMUL,
                                                     MATMULV2,
                                                     BATCH_MATMUL,
                                                     BATCH_MATMULV2
};
static const std::unordered_set<std::string> CUBE_ABLE_COMPRESS_SET{CONV2D,
                                                                    MATMULV2,
                                                                    FULLYCONNECTION,
                                                                    kConv2DTransposeD};
const std::unordered_set<std::string> FIXPIPE_DOUBLE_OUTPUT_SUPPORT_SET{CONV2D,
                                                                        DEPTHWISE_CONV2D};
const std::unordered_set<std::string> kAtomicWriteCubeSet {
        CONV2D_BACKPROPFILTERD, DEPTHWISECONV2DBACKPROPFILTERD
};
const std::unordered_set<ge::Format> MATMUL_OUTPUT_NOT_SUPPORT_SET{ge::FORMAT_ND,
                                                                   ge::FORMAT_NCHW,
                                                                   ge::FORMAT_NHWC,
                                                                   ge::FORMAT_HWCN,
                                                                   ge::FORMAT_NCDHW};
const std::string FIXPIPE_CONFIG_KEY = "Intrinsic_fix_pipe_";
const std::string UNIT_LIST_NAME = "unit_list";
const std::string FUNC_LIST = "_func_list";
const std::string DEPEND_UNITS = "_depend_unit";
const std::string kClipRelu = "clip_relu";
const uint32_t REPLACE_MERGE_FLAG = 2;
const bool ATTRTRUE = true;
const size_t kFixpipeNodeLimited = 2;
const size_t kPassMinSize = 2;
const uint32_t kPassFlag = 2;
const uint32_t kMaxDepth = 7;
const uint32_t kEltMaxDepth = 3;
const uint64_t SUPPORT_POST_ELEMWISE_BROADCAST = 0x01UL;
const uint64_t CONV2DTRANSPOSED_SUPPORT_MULTIOUT = 0x02UL;
const uint64_t kUseGmAtomicAdd = 0x04UL;
constexpr uint32_t MAX_CONFIG_MATCHLENG = 5;
constexpr uint32_t TRAN_CONFIG_INDEX = 3;
constexpr uint32_t TRAN_CONFIG_SECONDINDEX = 4;

FixPipeUnit::~FixPipeUnit() {
  dependunits_.clear();
  dependunitsindex_.clear();
  opnodes_.clear();
}
FixPipeNodeInfo::~FixPipeNodeInfo() {
  node_tofixpipelist_.clear();
}

inline ge::DataType TranFerString(const std::string &configstr) {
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

static CONFIGDTYPE TransFerConfig2Dtype(const std::string &configstr) {
  CONFIGDTYPE ret;
  ret.has_output_dtype = false;
  ret.input_dtype = ge::DT_UNDEFINED;
  ret.output_dtype = ge::DT_UNDEFINED;
  if (configstr.size() >= MAX_CONFIG_MATCHLENG) {
    std::string tmpsubstr = configstr.substr(0, TRAN_CONFIG_INDEX);
    if (tmpsubstr == "f32" || tmpsubstr == "f16" || tmpsubstr == "s32") {
      if (configstr.at(TRAN_CONFIG_INDEX) == '2') {
        std::string secondstr = configstr.substr(TRAN_CONFIG_SECONDINDEX);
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

bool ReadPlatFormConfig(const bool &skip_trans, std::vector<std::string> &unit_list,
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
  for (auto &iter : input_map[FIXPIPE_CONFIG_KEY + UNIT_LIST_NAME]) {
    if (skip_trans && iter == POSTTRANSFORMUNIT) {
      continue;
    }
    std::vector<std::string> &oplist = input_map[FIXPIPE_CONFIG_KEY + iter + FUNC_LIST];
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
      auto item = INSTRUCNAME2FIXPIPENAME.find(opname);
      if (item != INSTRUCNAME2FIXPIPENAME.end()) {
        outstring = item->second;
      }
      vector<std::string> &dtypelist = input_map[FIXPIPE_CONFIG_KEY + iter + "_" + opname];
      std::vector<CONFIGDTYPE> outputsinner;
      for (auto &dtype : dtypelist) {
        CONFIGDTYPE dtypestr = TransFerConfig2Dtype(dtype);
        outputsinner.push_back(dtypestr);
      }
      outputinnermap.emplace(make_pair(outstring, outputsinner));
    }
    std::vector<std::string> &depends_units = input_map[FIXPIPE_CONFIG_KEY + iter + DEPEND_UNITS];
    depends_list.emplace(make_pair(iter, depends_units));
    fixpipe_map.emplace(make_pair(iter, outputinnermap));
    unit_list.push_back(iter);
  }
  return true;
}

const std::vector<std::string> Split(std::string &str, const std::string &pattern) {
  std::string::size_type pos;
  std::vector<std::string> result;
  str += pattern;
  size_t m_size = str.size();
  for (size_t i = 0; i < m_size; i++) {
    pos = str.find(pattern, i);
    if (static_cast<size_t>(pos) < m_size) {
      std::string s = str.substr(i, pos - i);
      result.push_back(s);
      i = pos + pattern.size() - 1;
    }
  }
  return result;
}

size_t CalDSize(const ge::DataType &data_type) {
  size_t data_size = 0;
  switch (data_type) {
    case ge::DT_BOOL:
    case ge::DT_UINT8:
    case ge::DT_INT8:
    case ge::DT_INT4:
      data_size = sizeof(uint8_t);
      break;
    case ge::DT_FLOAT16:
    case ge::DT_UINT16:
    case ge::DT_INT16:
      data_size = sizeof(uint16_t);
      break;
    case ge::DT_FLOAT:
    case ge::DT_UINT32:
    case ge::DT_INT32:
      data_size = sizeof(uint32_t);
      break;
    case ge::DT_DOUBLE:
    case ge::DT_UINT64:
    case ge::DT_INT64:
      data_size = sizeof(uint64_t);
      break;
    default:
      break;
  }
  return data_size;
}

bool RemoveAnchor(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (outputanchor->IsLinkedWith(inputanchor)) {
    ge::GraphUtils::RemoveEdge(outputanchor, inputanchor);
    return true;
  }
  return false;
}

bool HasEdge(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (outputanchor->IsLinkedWith(inputanchor)) {
    return true;
  }
  return false;
}

bool AddEdges(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor, const ge::NodePtr output,
              const ge::NodePtr input) {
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

Status HasInput1Node(const ge::NodePtr &vectornode) {
  return HasInputNode(vectornode, 1);
}

Status HasInputNode(const ge::NodePtr &vectornode, const uint32_t &input_index) {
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

ge::NodePtr GetConstNode(const ge::NodePtr &vectornode, uint32_t &depth) {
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
    if (HasInputNode(vectornode, 0) == SUCCESS) {
      depth++;
      auto node = vectornode->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
      FE_LOGD("name = %s type = %s depth = %d", node->GetName().c_str(), node->GetType().c_str(), depth);
      return GetConstNode(node, depth);
    }
    return nullptr;
  }
}

ge::NodePtr HasConstNode(const ge::NodePtr &vectornode) {
  FE_LOGD("name = %s type = %s", vectornode->GetName().c_str(), vectornode->GetType().c_str());
  if (HasInputNode(vectornode, 1) != SUCCESS) {
    FE_LOGD("name = %s type = %s hast input 1 node ", vectornode->GetName().c_str(), vectornode->GetType().c_str());
    return nullptr;
  }
  auto input_node = vectornode->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (input_node->GetType() == CONSTANT) {
    FE_LOGD("name = %s type = %s is const node ", vectornode->GetName().c_str(), vectornode->GetType().c_str());
    return input_node;
  } else {
    uint32_t depth = 0;
    return GetConstNode(input_node, depth);
  }
}

template <typename T>
bool JudgedataImpl(uint8_t *data, const size_t &data_size) {
  T *shape_data = const_cast<T *>(reinterpret_cast<const T *>(data));
  for (size_t i = 0; i < static_cast<size_t>(data_size / sizeof(T)); i++) {
    if (shape_data[i] < 0) {
      FE_LOGD("shape_data = %f", static_cast<float>(shape_data[i]));
      return false;
    }
  }
  return true;
}

bool JudegedataUInt64(uint8_t *data, const size_t &data_size) {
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

bool JudgedataFp16(uint8_t *data, const size_t &data_size) {
  fe::fp16_t *shape_data = const_cast<fe::fp16_t *>(reinterpret_cast<const fe::fp16_t *>(data));
  for (size_t i = 0; i < (data_size / sizeof(int16_t)); i++) {
    if (shape_data[i].ToInt16() < 0) {
      return false;
    }
  }
  return true;
}

bool Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type) {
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

bool JudgeConstValue(const ge::NodePtr &vectornode) {
  auto constnode = HasConstNode(vectornode);
  if (constnode == nullptr || constnode->GetType() != CONSTANT) {
    FE_LOGD("hasnot find constnode");
    return false;
  }
  ge::GeTensorDescPtr cur_tensor_desc = constnode->GetOpDesc()->MutableOutputDesc(0);
  ge::GeTensorPtr weight_value = nullptr;
  FE_MAKE_SHARED(weight_value = std::make_shared<ge::GeTensor>(), return false);
  (void)ge::AttrUtils::MutableTensor(constnode->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_value);
  auto datatype = cur_tensor_desc->GetDataType();
  FE_LOGD("datatype = %d", static_cast<uint32_t>(datatype));
  return Judgedata(const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(weight_value->GetData().data())),
                   weight_value->GetData().size(), datatype);
}

bool CheckIsInVector(const std::vector<FixPipeNodeInfo> &m_opnodes, const uint32_t &index) {
  if (m_opnodes.size() == 0) {
    return false;
  }
  if (index <= (m_opnodes.size() - 1)) {
    return true;
  }
  return false;
}

bool HasCorrectInput(const ge::NodePtr &node, const std::vector<CONFIGDTYPE> &inout_inner) {
  for (const auto &inputdesc : node->GetOpDesc()->GetAllInputsDescPtr()) {
    if (inputdesc == nullptr) {
      continue;
    }
    bool input_judge_flag = false;
    auto data_type = inputdesc->GetDataType();
    FE_LOGD("HasCorrectInOutPut node input datatype = %u", static_cast<uint32_t>(data_type));
    for (const auto &data_type_config : inout_inner) {
      if (!data_type_config.has_output_dtype && (data_type_config.input_dtype == data_type)) {
        FE_LOGD("HasCorrectInOutPut node input datatype");
        input_judge_flag = true;
        break;
      }
    }
    if (!input_judge_flag) {
      FE_LOGD("HasCorrectInOutPut dont match node input datatype");
      return false;
    }
  }
  return true;
}

void ConstrucDTypeRuleForNode(const std::vector<CONFIGDTYPE> &inout_inner,
                              std::unordered_map<ge::DataType, std::unordered_set<ge::DataType>> &find_map) {
  for (const auto &data_type_config : inout_inner) {
    FE_LOGD("HasCorrectInOutPut rule = %d %u %u", data_type_config.has_output_dtype,
            data_type_config.input_dtype,
            data_type_config.output_dtype);
    if (data_type_config.has_output_dtype) {
      auto iter = find_map.find(data_type_config.input_dtype);
      if (iter == find_map.end()) {
        FE_LOGD("HasCorrectInOutPut insert input %u %u",
                data_type_config.input_dtype,
                data_type_config.output_dtype);
        std::unordered_set<ge::DataType> out_datatype;
        out_datatype.insert(data_type_config.output_dtype);
        find_map.emplace(make_pair(data_type_config.input_dtype, out_datatype));
      } else {
        FE_LOGD("HasCorrectInOutPut has input %u",
                data_type_config.input_dtype);
        auto iiter = iter->second.find(data_type_config.output_dtype);
        if (iiter == iter->second.end()) {
          FE_LOGD("HasCorrectInOutPut insert output %u",
                  data_type_config.output_dtype);
          iter->second.insert(data_type_config.output_dtype);
        } else {
          FE_LOGD("HasCorrectInOutPut has output %u",
                  data_type_config.output_dtype);
        }
      }
    }
  }
  for (const auto &iter : find_map) {
    FE_LOGD("HasCorrectInOutPut rule input datatype = %u", static_cast<uint32_t>(iter.first));
    for (ge::DataType out_type : iter.second) {
       FE_LOGD("HasCorrectInOutPut rule output datatype = %u", static_cast<uint32_t>(out_type));
    }
  }
}

bool HasCorrectOutPut(const ge::NodePtr &node, const std::vector<CONFIGDTYPE> &inout_inner) {
  std::unordered_map<ge::DataType, std::unordered_set<ge::DataType>> find_map;
  ConstrucDTypeRuleForNode(inout_inner, find_map);
  for (const auto &inputdesc : node->GetOpDesc()->GetAllInputsDescPtr()) {
    if (inputdesc == nullptr) {
      continue;
    }
    auto data_type = inputdesc->GetDataType();
    auto iter = find_map.find(data_type);
    if (iter == find_map.end()) {
      FE_LOGD("HasCorrectInOutPut rule skip not rule datatype = %u", static_cast<uint32_t>(data_type));
      continue;
    }
    FE_LOGD("HasCorrectInOutPut rule match datatype = %u", static_cast<uint32_t>(data_type));
    if (node->GetOpDesc()->GetAllOutputsDescSize() == 0) {
      FE_LOGD("HasCorrectInOutPut rule match outdatatypesize = 0");
      return false;
    }
    bool find_flag = false;
    for (const auto &outputdesc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
      if (outputdesc == nullptr) {
        continue;
      }
      auto out_data_type = outputdesc->GetDataType();
      FE_LOGD("HasCorrectInOutPut rule find out_data_type = %u", static_cast<uint32_t>(out_data_type));
      auto iiter = iter->second.find(out_data_type);
      if (iiter != iter->second.end()) {
        FE_LOGD("HasCorrectInOutPut rule match out_data_type");
        find_flag = true;
        break;
      }
    }
    if (!find_flag) {
      FE_LOGD("HasCorrectInOutPut rule cant match inout_data_type");
      return false;
    }
  }
  FE_LOGD("HasCorrectInOutPut rule default match inout_data_type");
  return true;
}

bool HasCorrectInOutPut(const ge::NodePtr &node, const std::vector<CONFIGDTYPE> &inout_inner) {
  bool need_input_judge = false;
  bool need_inout_judge = false;
  bool need_judge = true;
  if (ge::AttrUtils::GetBool(node->GetOpDesc(), ATTR_NEEDJUDGE_DTYPE, need_judge)) {
    return true;
  }
  (void)ge::AttrUtils::SetBool(node->GetOpDesc(), ATTR_NEEDJUDGE_DTYPE, need_judge);
  for (const auto &data_type_config : inout_inner) {
    if (!need_input_judge && !data_type_config.has_output_dtype && data_type_config.input_dtype != ge::DT_UNDEFINED) {
      need_input_judge = true;
    } else if (!need_inout_judge && data_type_config.has_output_dtype &&
               data_type_config.input_dtype != ge::DT_UNDEFINED && data_type_config.output_dtype != ge::DT_UNDEFINED) {
      need_inout_judge = true;
    }
  }
  if (need_input_judge) {
    if (!HasCorrectInput(node, inout_inner)) {
      return false;
    }
  }
  if (need_inout_judge) {
    if (!HasCorrectOutPut(node, inout_inner)) {
      return false;
    }
  }
  FE_LOGD("HasCorrectInOutPut default match node input datatype");
  return true;
}

bool HasCorrectInOutPutNodeDataTypeForPrePass(const ge::NodePtr &node,
                                              const std::map<std::string, \
                                              std::map<std::string, \
                                              std::vector<CONFIGDTYPE>>> &fixpipe_map) {
  auto node_type = node->GetType();
  FE_LOGD("HasCorrectInOutPutNodeDataTypeForPrePass node_name = %s type = %s",
          node->GetName().c_str(), node_type.c_str());
  std::string unit_name;
  if (node_type == RELU || node_type == LEAKY_RELU || node_type == RELU6 ||
      node_type == PRELU) {
    unit_name = PREACTUNIT;
  } else if (node_type == ASCEND_DEQUANT || node_type == ASCEND_QUANT) {
    unit_name = PRECONVUNIT;
  } else {
    FE_LOGD("HasCorrectInOutPutNodeDataTypeForPrePass node not in fixpipe unit");
    return false;
  }
  auto iter = fixpipe_map.find(unit_name);
  if (iter == fixpipe_map.end()) {
    FE_LOGD("HasCorrectInOutPutNodeDataTypeForPrePass cannot find config unit");
    return false;
  }
  auto iiter = iter->second.find(node_type);
  if (iiter == iter->second.end()) {
    FE_LOGD("HasCorrectInOutPutNodeDataTypeForPrePass cannot find config node");
    return false;
  }
  return HasCorrectInOutPut(node, iiter->second);
}

ge::NodePtr GetMergeNodeWithCubeNode(const ge::NodePtr &node_ptr) {
  if (CUBE_ABLE_COMPRESS_SET.count(node_ptr->GetType()) == 0 && kCubeCompressOpList.count(node_ptr->GetType()) == 0) {
    return nullptr;
  }
  ge::Node::Vistor<ge::NodePtr> out_nodes = node_ptr->GetOutDataNodes();
  for (auto &merge_node : out_nodes) {
    if (merge_node->GetType() == MERGE) {
      FE_LOGD("GetMergeNodeWithCubeNode mergenode name = %s type = %s",
              merge_node->GetName().c_str(), merge_node->GetType().c_str());
      return merge_node;
    }
  }
  return nullptr;
}

bool IsInCubeVector(const ge::NodePtr &node_ptr) {
  const std::lock_guard<std::mutex> lock(mutex_);
  auto iter = std::find(CUBE_OP_TYPE_VEC.begin(), CUBE_OP_TYPE_VEC.end(), node_ptr->GetType());
  if (iter == CUBE_OP_TYPE_VEC.end()) {
    FE_LOGD("IsCubeOpType isn't node name = %s type = %s", node_ptr->GetName().c_str(), node_ptr->GetType().c_str());
    return false;
  }
  FE_LOGD("IsCubeOpType is node name = %s type = %s", node_ptr->GetName().c_str(), node_ptr->GetType().c_str());
  if (kCubeCompressOpList.count(node_ptr->GetType()) != 0) {
    FE_LOGD("IsCubeOpType compressconv2d dont fixpipe again name = %s type = %s",
            node_ptr->GetName().c_str(), node_ptr->GetType().c_str());
    return false;
  }
  return true;
}

bool JudgeMergeInput(const ge::NodePtr &merge_node) {
  if (HasInputNode(merge_node, 0) != SUCCESS) {
    FE_LOGD("name = %s type = %s hast input 0node ", merge_node->GetName().c_str(), merge_node->GetType().c_str());
    return false;
  }
  if (HasInputNode(merge_node, 1) != SUCCESS) {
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
  FE_LOGD("IsCubeOpType cube canbe replace name = %s type = %s",
          merge_node->GetName().c_str(), merge_node->GetType().c_str());
  return true;
}

uint32_t IsCubeOpType(const ge::NodePtr &node_ptr) {
  bool fake_cube = false;
  (void)ge::AttrUtils::GetBool(node_ptr->GetOpDesc(), kAttrFakeCubeNode, fake_cube);
  if (fake_cube) {
    return 1;
  }
  bool ret = IsInCubeVector(node_ptr);
  if (!ret) {
    return 0;
  }
  auto merge_node = GetMergeNodeWithCubeNode(node_ptr);
  if (merge_node == nullptr) {
    return 1;
  }
  ret = JudgeMergeInput(merge_node);
  if (!ret) {
    return 1;
  }
  return REPLACE_MERGE_FLAG;
}

bool IsEltwiseNode(const ge::NodePtr &node) {
  const std::string op_type = node->GetType();
  if (op_type == ELTWISE || op_type == ADD || op_type == SUB) {
    return true;
  }
  return false;
}

bool CheckCycle(const ge::NodePtr &cur_node, const ge::Node::Vistor<ge::NodePtr> &all_nodes,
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

bool CheckEltwiseCycleExist(const ge::NodePtr &cur_node,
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

bool HasConv2dTransposeSupportMultiOutput(const ge::NodePtr &node) {
  uint64_t conv2dtranposed_support_multiout_attr = 0UL;
  auto op_desc = node->GetOpDesc();
  (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, conv2dtranposed_support_multiout_attr);
  if (conv2dtranposed_support_multiout_attr == CONV2DTRANSPOSED_SUPPORT_MULTIOUT) {
    return true;
  }
  return false;
}

void SetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc) {
  if (kAtomicWriteCubeSet.count(op_desc->GetType()) != 0) {
    uint64_t fixpipe_support_attr = 0UL;
    (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, fixpipe_support_attr);
    fixpipe_support_attr = fixpipe_support_attr | kUseGmAtomicAdd;
    ge::AttrUtils::SetInt(op_desc, kSupportFixPipeAbility, fixpipe_support_attr);
    FE_LOGD("Set use gm atomic add ability attr for op[%s, %s].", op_desc->GetNamePtr(), op_desc->GetTypePtr());
  }
}

bool IsCubeAtomicWrite(const ge::OpDescPtr &op_desc) {
  uint64_t fixpipe_support_attr = 0UL;
  (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, fixpipe_support_attr);
  return (fixpipe_support_attr & kUseGmAtomicAdd) == kUseGmAtomicAdd;
}
}  // namespace fe
