/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ascir_utils.h"

#include <sstream>
#include <fstream>
#include <iomanip>
#include "graph/utils/type_utils.h"
#include "graph_utils.h"
#include "mmpa/mmpa_api.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "ascend_ir/utils/ascend_graph_code_dumper.h"
#include "file_utils.h"
#include "graph/ge_context.h"

namespace {
constexpr int32_t DUMP_ID_WIDTH = 8;
const int32_t kBaseOfIntegerValue = 10;
}

namespace ascir::utils {
static std::string DtypeToStr(ge::DataType dtype) {
  const char *TypeName[] = {
      [ge::DT_FLOAT] = "float32", [ge::DT_FLOAT16] = "float16", [ge::DT_INT8] = "int8_t",
      [ge::DT_INT32] = "int32_t", [ge::DT_UINT8] = "uint8_t",   "",
      [ge::DT_INT16] = "int16_t", [ge::DT_UINT16] = "uint16_t", [ge::DT_UINT32] = "uint32_t",
      [ge::DT_INT64] = "int64_t", [ge::DT_UINT64] = "uint64_t",
  };

  if (dtype >= sizeof(TypeName) / sizeof(TypeName[0])) {
    return ge::TypeUtils::DataTypeToSerialString(dtype);
  }
  return TypeName[dtype];
};

std::stringstream GetDumpGraphPrefixAndCreateDir() {
  std::stringstream stream_file_name;
  char dump_graph_path[MMPA_MAX_PATH] = {'\0'};
  auto res = mmGetEnv("DUMP_GRAPH_PATH", &(dump_graph_path[0U]), static_cast<uint32_t>(MMPA_MAX_PATH));
  if (res == EN_OK) {
    const std::string dump_graph_path_str(dump_graph_path);
    stream_file_name << (dump_graph_path_str.empty() ? "" : dump_graph_path_str + "/");
  } else {
    stream_file_name << "./";
    std::string ascend_work_path;
    (void)ge::GetAscendWorkPath(ascend_work_path);
    if (!ascend_work_path.empty()) {
      stream_file_name.str("");
      stream_file_name << (ascend_work_path + "/");
    }
  }
  stream_file_name << "ascgen_dump_pid_";
  stream_file_name << mmGetPid() << "/";
  if (mmAccess2(stream_file_name.str().c_str(), M_F_OK) != EN_OK) {
    if (ge::CreateDir(stream_file_name.str()) != 0) {
      GELOGW("[DumpGraph][CreateDir] Create dump graph dir failed, path:%s", stream_file_name.str().c_str());
      stream_file_name.str("");
      stream_file_name << "./";
    }
  }
  return stream_file_name;
}

static std::string ComputeTypeToStr(ge::ComputeType compute_type) {
  static const std::map<ge::ComputeType, std::string> type_to_str = {
    {ge::ComputeType::kComputeLoad, "load"},
    {ge::ComputeType::kComputeStore, "store"},
    {ge::ComputeType::kComputeReduceStore, "reduce_store"},
    {ge::ComputeType::kComputeElewise, "elewise"},
    {ge::ComputeType::kComputeBroadcast, "broadcast"},
    {ge::ComputeType::kComputeReduce, "reduce"},
    {ge::ComputeType::kComputeConcat, "concat"},
    {ge::ComputeType::kComputeTranspose, "transpose"},
    {ge::ComputeType::kComputeInvalid, "invalid"}
  };

  auto it = type_to_str.find(compute_type);
  if (it != type_to_str.end()) {
    return it->second;
  }
  return "unknown";
}

static std::string ApiTypeToStr(ge::ApiType compute_type) {
  const char *TypeName[] = {
      [static_cast<int32_t>(ge::ApiType::kAPITypeBuffer)] = "Buffer",
      [static_cast<int32_t>(ge::ApiType::kAPITypeCompute)] = "Compute",
  };

  if (static_cast<size_t>(compute_type) >= sizeof(TypeName) / sizeof(TypeName[0])) {
    return "unknown";
  }
  return TypeName[static_cast<size_t>(compute_type)];
};

static std::string ComputeUnitToStr(ge::ComputeUnit compute_unit) {
  const char *TypeName[] = {
      [static_cast<int32_t>(ge::ComputeUnit::kUnitNone)] = "None",
      [static_cast<int32_t>(ge::ComputeUnit::kUnitMTE1)] = "MTE1",
      [static_cast<int32_t>(ge::ComputeUnit::kUnitMTE2)] = "MTE2",
      [static_cast<int32_t>(ge::ComputeUnit::kUnitMTE3)] = "MTE3",
      [static_cast<int32_t>(ge::ComputeUnit::kUnitScalar)] = "Scalar",
      [static_cast<int32_t>(ge::ComputeUnit::kUnitVector)] = "Vector",
      [static_cast<int32_t>(ge::ComputeUnit::kUnitCube)] = "Cube",
  };

  if (static_cast<size_t>(compute_unit) >= sizeof(TypeName) / sizeof(TypeName[0])) {
    return "unknown";
  }
  return TypeName[static_cast<size_t>(compute_unit)];
}

static std::string AllocTypeToStr(ge::AllocType alloc_type) {
  const char *TypeName[] = {
      [static_cast<int32_t>(ge::AllocType::kAllocTypeGlobal)] = "Global",
      [static_cast<int32_t>(ge::AllocType::kAllocTypeL1)] = "L1",
      [static_cast<int32_t>(ge::AllocType::kAllocTypeL2)] = "L2",
      [static_cast<int32_t>(ge::AllocType::kAllocTypeBuffer)] = "Buffer",
      [static_cast<int32_t>(ge::AllocType::kAllocTypeQueue)] = "Queue",
  };

  if (static_cast<size_t>(alloc_type) >= sizeof(TypeName) / sizeof(TypeName[0])) {
    return "unknown";
  }
  return TypeName[static_cast<size_t>(alloc_type)];
}

static std::string MemHardwareToStr(ge::MemHardware mem_hardware) {
  const char *TypeName[] = {
      [static_cast<int32_t>(ge::MemHardware::kMemHardwareGM)] = "GM",
      [static_cast<int32_t>(ge::MemHardware::kMemHardwareUB)] = "UB",
  };

  if (static_cast<size_t>(mem_hardware) >= sizeof(TypeName) / sizeof(TypeName[0])) {
    return "unknown";
  }
  return TypeName[static_cast<size_t>(mem_hardware)];
}

static std::string PositionToStr(ge::Position position) {
  static const std::map<ge::Position, std::string> position_to_str = {
    {ge::Position::kPositionGM, "TPosition::GM"},
    {ge::Position::kPositionVecIn, "TPosition::VECIN"},
    {ge::Position::kPositionVecCalc, "TPosition::VECCALC"},
    {ge::Position::kPositionVecOut, "TPosition::VECOUT"}
  };
  auto it = position_to_str.find(position);
  if (it != position_to_str.end()) {
    return it->second;
  }
  return "unknown";
}

static std::stringstream &AxisListStr(std::stringstream &ss, const ascir::Graph &graph,
                                      const std::vector<ascir::AxisId> &axis_list) {
  auto axis = graph.GetAllAxis();
  for (auto axis_id : axis_list) {
    ss << axis[axis_id]->name << ", ";
  }
  return ss;
}

static std::stringstream &SizeExprListStr(std::stringstream &ss, const ascir::Graph &graph,
                                          const std::vector<ascir::SizeExpr> &size_expr_list) {
  (void)graph;
  for (auto &size_expr : size_expr_list) {
    ss << std::string(size_expr.Str().get()) << ", ";
  }
  return ss;
}

static std::stringstream &GraphNameStr(std::stringstream &ss, const ascir::Graph &graph) {
  ss << "Graph: " << graph.GetName() << std::endl;
  return ss;
}

static std::stringstream &GraphSizeStr(std::stringstream &ss, const ascir::Graph &graph) {
  ss << "Sizes:" << std::endl;
  auto all_size_var = graph.GetAllSizeVar();
  for (const auto &size_var : all_size_var) {
    if (size_var->expr.GetExprType() == ge::ExprType::kExprVariable) {
      ss << "  " << size_var->expr.Str().get() << ": VAR" << std::endl;
    } else if (size_var->expr.GetExprType() <= ge::ExprType::kExprConstantRation) {
      int64_t val;
      size_var->expr.GetConstValue(val);
      ss << "  " << size_var->expr.Str().get() << ": CONST(" << val << ")" << std::endl;
    } else {
      //
    }
  }

  return ss;
}

static std::stringstream &GraphAxisStr(std::stringstream &ss, const ascir::Graph &graph) {
  ss << "Axis:" << std::endl;
  auto all_axis = graph.GetAllAxis();
  for (auto &axis : all_axis) {
    ss << "  " << axis->name << ": " << std::string(axis->size.Str().get()) << ", ";

    const char *axis_type_str[] = {
        [ascir::Axis::Type::kAxisTypeOriginal] = "ORIGINAL",   [ascir::Axis::Type::kAxisTypeBlockOuter] = "BLOCK_OUT",
        [ascir::Axis::Type::kAxisTypeBlockInner] = "BLOCK_IN", [ascir::Axis::Type::kAxisTypeTileOuter] = "TILE_OUT",
        [ascir::Axis::Type::kAxisTypeTileInner] = "TILE_IN",   [ascir::Axis::Type::kAxisTypeMerged] = "MERGED"};
    ss << axis_type_str[axis->type];

    if (axis->from.size() > 0) {
      ss << ", from: {";
      for (auto from_axis : axis->from) {
        ss << all_axis[from_axis]->name << ", ";
      }
      ss << "}";
    }

    ss << ", align: " << axis->align;
    ss << ", allow_oversize_axis: " << axis->allow_oversize_axis;
    ss << ", allow_unaligned_tail: " << axis->allow_unaligned_tail;

    ss << std::endl;
  }
  return ss;
}

template <typename T>
static void PrintTensorData(const T *data, size_t len, std::stringstream &ss) {
  bool first = true;
  for (size_t i = 0; i < len; ++i) {
    if (first) {
      first = false;
    } else {
      ss << ',';
    }
    ss << data[i];
  }
}

static void PrintShape(const ge::GeShape &shape, std::stringstream &ss) {
  ss << "Shape[";
  PrintTensorData(shape.GetDims().data(), shape.GetDims().size(), ss);
  ss << "]";
}

static void PrintTensor(const ge::GeTensor &t, std::stringstream &ss) {
  auto &shape = t.GetTensorDesc().GetShape();
  if (shape.GetDimNum() > 1 || shape.GetShapeSize() > 64) {
    PrintShape(shape, ss);
    return;
  }
  if (shape.GetDimNum() == 1) {
    ss << '[';
  }

#define PT(type)                                                                               \
  PrintTensorData(static_cast<const type *>(static_cast<const void *>(t.GetData().GetData())), \
                  t.GetData().GetSize() / sizeof(type), ss)

#define CASE(gdt, cdt) \
  case gdt:            \
    PT(cdt);           \
    break

  switch (t.GetTensorDesc().GetDataType()) {
    CASE(ge::DT_FLOAT, float);
    CASE(ge::DT_INT8, int8_t);
    CASE(ge::DT_INT32, int32_t);
    CASE(ge::DT_UINT8, uint8_t);
    CASE(ge::DT_INT16, int16_t);
    CASE(ge::DT_UINT16, uint16_t);
    CASE(ge::DT_UINT32, uint32_t);
    CASE(ge::DT_INT64, int64_t);
    CASE(ge::DT_UINT64, uint64_t);
    CASE(ge::DT_DOUBLE, double);
    CASE(ge::DT_BOOL, bool);
      // does not support float16
    default:
      ss << "Data type " << DtypeToStr(t.GetTensorDesc().GetDataType()) << ", ";
      PrintShape(shape, ss);
      break;
  }
#undef CASE
#undef PT

  if (shape.GetDimNum() == 1) {
    ss << ']';
  }
}

static std::stringstream &NodeAttrStr(std::stringstream &ss, const ascir::Graph &graph, ascir::NodeView &node,
                                      bool verbose = false) {
  // Node ir attrs
  for (auto attr_name : node->GetOpDesc()->GetIrAttrNames()) {
    ss << "    ." << attr_name << " = ";
    ge::AnyValue value;
    node->GetOpDesc()->GetAttr(attr_name, value);

    if (value.GetValueType() == ge::AnyValue::VT_INT) {
      ss << *value.Get<int64_t>();
    } else if (value.GetValueType() == ge::AnyValue::VT_FLOAT) {
      ss << *value.Get<float>();
    } else if (value.GetValueType() == ge::AnyValue::VT_STRING) {
      ss << *value.Get<string>();
    } else if (value.GetValueType() == ge::AnyValue::VT_TENSOR) {
      auto tensor = value.Get<ge::GeTensor>();
      PrintTensor(*tensor, ss);
    } else {
      ss << "Value of " << value.GetValueType();
    }
    ss << std::endl;
  }

  // Node sched axis
  ss << "    .axis = "
     << "{";
  auto all_axis = graph.GetAllAxis();
  for (auto axis_id : node->attr.sched.axis) {
    ss << all_axis[axis_id]->name << ", ";
  }
  ss << "}" << std::endl;

  if (verbose) {
    const auto loop_axis = node->attr.sched.loop_axis;
    if ((loop_axis >= 0) && (loop_axis < static_cast<int64_t>(all_axis.size()))) {
      ss << "    .loop_axis = " << all_axis[loop_axis]->name << std::endl;
    }
  }

  ss << "    .api:" << std::endl;
  ss << "      .compute_type = " << ComputeTypeToStr(node->attr.api.compute_type) << std::endl;
  if (verbose) {
    ss << "      .type = " << ApiTypeToStr(node->attr.api.type) << std::endl;
    ss << "      .unit = " << ComputeUnitToStr(node->attr.api.unit) << std::endl;
  }

  return ss;
}

static std::stringstream &NodeInputStr(std::stringstream &ss, const ascir::Graph &graph, ge::InDataAnchorPtr &in_anchor,
                                       bool verbose) {
  (void)verbose;
  (void)graph;
  auto input_name = in_anchor->GetOwnerNode()->GetOpDesc()->GetInputNameByIndex(in_anchor->GetIdx());
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  if (peer_out_anchor == nullptr) {
    ss << "    ." << input_name << " = " << "nil" << std::endl;
  } else {
    auto peer_name = peer_out_anchor->GetOwnerNode()->GetName();
    auto peer_output_name = in_anchor->GetOwnerNode()->GetOpDesc()->GetOutputNameByIndex(peer_out_anchor->GetIdx());
    ss << "    ." << input_name << " = " << peer_name << "." << peer_output_name << std::endl;
  }

  return ss;
}

static std::stringstream &NodeOutputStr(std::stringstream &ss, const ascir::Graph &graph, ge::AscNode &node,
                                        ge::AscTensorAttr &output_attr, size_t output_idx, bool verbose) {
  auto output_name = node.GetOpDesc()->GetOutputNameByIndex(output_idx);
  auto dtype = node.GetOpDesc()->GetOutputDesc(output_idx).GetDataType();
  ss << "    ." << output_name << ".dtype = " << DtypeToStr(dtype) << std::endl;

  ss << "    ." << output_name << ".axis = " << "{";
  AxisListStr(ss, graph, output_attr.axis);
  ss << "}" << std::endl;

  ss << "    ." << output_name << ".repeats = " << "{";
  SizeExprListStr(ss, graph, output_attr.repeats);
  ss << "}" << std::endl;

  ss << "    ." << output_name << ".strides = " << "{";
  SizeExprListStr(ss, graph, output_attr.strides);
  ss << "}" << std::endl;

  ss << "    ." << output_name << ".vectorized_axis = " << "{";
  AxisListStr(ss, graph, output_attr.vectorized_axis);
  ss << "}" << std::endl;

  ss << "    ." << output_name << ".vectorized_strides = " << "{";
  SizeExprListStr(ss, graph, output_attr.vectorized_strides);
  ss << "}" << std::endl;

  if (verbose) {
    ss << "    ." << output_name << ".mem:" << std::endl;
    ss << "      .tensor_id = " << output_attr.mem.tensor_id << std::endl;
    ss << "      .alloc_type = " << AllocTypeToStr(output_attr.mem.alloc_type) << std::endl;
    ss << "      .hardware = " << MemHardwareToStr(output_attr.mem.hardware) << std::endl;
    ss << "      .position = " << PositionToStr(output_attr.mem.position) << std::endl;
    ss << "      .buf_ids = {";
    for (const auto buf_id : output_attr.mem.buf_ids) {
      ss << buf_id << ", ";
    }
    ss << "}" << std::endl;

    if (output_attr.mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
      ss << "    ." << output_name << ".buf:" << std::endl;
      ss << "      .id = " << output_attr.buf.id << std::endl;
    } else if (output_attr.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
      ss << "    ." << output_name << ".que:" << std::endl;
      ss << "      .id = " << output_attr.que.id << std::endl;
      ss << "      .depth = " << output_attr.que.depth << std::endl;
      ss << "      .buf_num = " << output_attr.que.buf_num << std::endl;
    }

    ss << "    ." << output_name << ".opt:" << std::endl;
    ss << "      .reuse_id = " << IdentifierToStr(output_attr.opt.reuse_id) << std::endl;
    ss << "      .ref_tensor = " << IdentifierToStr(output_attr.opt.ref_tensor) << std::endl;
    ss << "      .merge_scope = " << IdentifierToStr(output_attr.opt.merge_scope) << std::endl;
  }

  return ss;
}

static bool IsNoNeedDump() {
  char dump_ge_graph[MMPA_MAX_PATH] = {'\0'};
  const int32_t res = mmGetEnv("DUMP_GE_GRAPH", &(dump_ge_graph[0U]), static_cast<uint32_t>(MMPA_MAX_PATH));
  if (res != EN_OK) {
    return true;
  }
  auto dump_level = (dump_ge_graph[0U] != '\0') ? std::strtol(&(dump_ge_graph[0U]), nullptr, kBaseOfIntegerValue)
                                                : static_cast<int64_t>(ge::DumpLevel::NO_DUMP);
  if ((dump_level == static_cast<int64_t>(ge::DumpLevel::NO_DUMP)) ||
      (dump_level >= static_cast<int64_t>(ge::DumpLevel::DUMP_WITH_OUT_DESC))) {
    return true;
  }
  return false;
}

void DumpGraph(const ascir::Graph &graph, const std::string &suffix, const uint32_t graph_id, const bool verbose) {
  if (IsNoNeedDump()) {
    return;
  }

  static uint64_t total_id{0UL};
  static std::stringstream prefix = GetDumpGraphPrefixAndCreateDir();
  std::stringstream ss;
  ss << prefix.str();
  const auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  ge::GraphUtils::DumpGrphToOnnx(*compute_graph, ss.str(), suffix);
  auto dump_asc_graph = DebugStr(graph, verbose);
  ss << "ascgraph_" << std::setw(DUMP_ID_WIDTH) << std::setfill('0') << total_id++;
  ss << "_" << graph.GetName() << "_" << suffix << "_" << graph_id << ".txt";
  std::ofstream f_stream(ss.str());
  if (f_stream.is_open()) {
    f_stream << dump_asc_graph << std::endl;
    f_stream.close();
  }
}

void DumpImplGraphs(const std::vector<ascir::Graph> &graphs, const std::string &suffix) {
  if (IsNoNeedDump()) {
    return;
  }
  for (size_t i = 0UL; i < graphs.size(); ++i) {
    DumpGraph(graphs[i], std::to_string(i) + "_" + suffix, i, true);
  }
}

void DumpPyCode(const ge::AscGraph &graph) {
  if (IsNoNeedDump()) {
    return;
  }
  static std::stringstream prefix = GetDumpGraphPrefixAndCreateDir();
  std::stringstream ss;
  ss << prefix.str();
  ss << graph.GetName() << "_graph_builder.py";
  ge::ascir::PythonCodeDumper dumper;
  (void)dumper.Dump(graph, ss.str());
}

std::string IdentifierToStr(ascir::Identifier id) {
  if (id == ge::kIdNone) {
    return "nil";
  } else {
    return std::to_string(id);
  }
}

std::string DebugStr(const ascir::Graph &graph, bool verbose) {
  std::stringstream ss;

  GraphNameStr(ss, graph);
  GraphSizeStr(ss, graph);
  GraphAxisStr(ss, graph);

  ss << "Nodes:" << std::endl;
  size_t idx = 0UL;
  for (auto node : graph.GetAllNodes()) {
    // Node name and exec_order
    ss << "  " << node->GetName() << ": " << node->GetType() << " (" << idx++ << ")" << std::endl;

    NodeAttrStr(ss, graph, node, verbose);

    // Node inputs
    for (uint32_t index = 0U; index < node->GetAllInDataAnchorsSize(); index++) {
      auto in_anchor = node->GetInDataAnchor(index);
      if (in_anchor == nullptr) {
        continue;
      }
      NodeInputStr(ss, graph, in_anchor, verbose);
    }

    // Node outputs
    for (size_t i = 0UL; i < node->outputs().size(); i++) {
      NodeOutputStr(ss, graph, *node, node->outputs[i].attr, i, verbose);
    }
  }

  return ss.str();
}

std::string DebugHintGraphStr(const ascir::HintGraph &graph) {
  return DebugStr(graph, false);
}

std::string DebugImplGraphStr(const ascir::ImplGraph &graph) {
  return DebugStr(graph, true);
}

void DumpScheduleResult(const ScheduleResult &schedule_result,
                        const std::string &suffix,
                        uint32_t graph_id,
                        bool verbose) {
  for (const auto &schedule_group : schedule_result.schedule_groups) {
    for (const auto &impl_graph : schedule_group.impl_graphs) {
      ascir::utils::DumpGraph(impl_graph, suffix, graph_id, verbose);
    }
  }
}
}  // namespace ascir::utils