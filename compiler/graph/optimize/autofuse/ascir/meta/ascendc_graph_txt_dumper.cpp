/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascendc_graph_txt_dumper.h"

#include <sstream>
#include <functional>
#include <algorithm>
#include "graph/utils/type_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace ascir {
namespace dumper {

// =============================================================================
// 工具函数实现
// =============================================================================

int GetAxisTypePriority(ge::Axis::Type type) {
  switch (type) {
    case ge::Axis::Type::kAxisTypeBlockOuter: return 1;
    case ge::Axis::Type::kAxisTypeBlockInner: return 2;
    case ge::Axis::Type::kAxisTypeTileOuter: return 3;
    case ge::Axis::Type::kAxisTypeTileInner: return 4;
    case ge::Axis::Type::kAxisTypeOriginal: return 5;
    case ge::Axis::Type::kAxisTypeMerged: return 6;
    default: return 999;
  }
}

std::string GetAxisTypeSuffix(ge::Axis::Type type) {
  switch (type) {
    case ge::Axis::Type::kAxisTypeTileOuter: return "TILE_OUT";
    case ge::Axis::Type::kAxisTypeBlockOuter: return "BLOCK_OUT";
    case ge::Axis::Type::kAxisTypeBlockInner: return "BLOCK_IN";
    case ge::Axis::Type::kAxisTypeTileInner: return "TILE_IN";
    default: return "";
  }
}

std::map<ge::AxisId, std::string> BuildAxisIdToNameMap(const std::vector<ge::AxisPtr> &axes) {
  std::map<ge::AxisId, std::string> id_to_name;
  for (const auto &axis : axes) {
    id_to_name[axis->id] = axis->name;
  }
  return id_to_name;
}

std::map<int64_t, ge::Axis::Type> BuildAxisIdToTypeMap(const std::vector<ge::AxisPtr> &axes) {
  std::map<int64_t, ge::Axis::Type> id_to_type;
  for (const auto &axis : axes) {
    id_to_type[axis->id] = axis->type;
  }
  return id_to_type;
}

std::string ExtractDtypeFromTensorType(const std::string &tensor_type) {
  // tensor_type 格式: f32[...] 或 float32[...]
  size_t pos = tensor_type.find('[');
  if (pos != std::string::npos) {
    std::string dtype = tensor_type.substr(0, pos);
    // 转换简写为完整名称
    if (dtype == "f32") return "float32";
    if (dtype == "f16") return "float16";
    if (dtype == "i32") return "int32";
    if (dtype == "i8") return "int8";
    if (dtype == "i16") return "int16";
    if (dtype == "bf16") return "bfloat16";
    return dtype;
  }
  return tensor_type;
}

std::string ExtractAxisListFromTensorType(const std::string &tensor_type) {
  size_t pos = tensor_type.find('[');
  if (pos != std::string::npos) {
    return tensor_type.substr(pos);
  }
  return "[]";
}

std::vector<std::string> CollectInputNames(const ascir::Graph &graph, const ge::AscNodePtr &node) {
  (void)graph;
  std::vector<std::string> input_names;

  for (uint32_t index = 0U; index < node->GetAllInDataAnchorsSize(); index++) {
    auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(index));
    if (in_anchor == nullptr) {
      input_names.push_back("nil");
      continue;
    }
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      input_names.push_back("nil");
    } else {
      auto peer_name = peer_out_anchor->GetOwnerNode()->GetName();
      int32_t out_idx = peer_out_anchor->GetIdx();
      // 检查源节点是否有多个输出，如果有则显示索引
      auto peer_node = peer_out_anchor->GetOwnerNode();
      if (peer_node && peer_node->GetAllOutDataAnchorsSize() > 1) {
        input_names.push_back(peer_name + ".y[" + std::to_string(out_idx) + "]");
      } else {
        input_names.push_back(peer_name + ".y");
      }
    }
  }
  return input_names;
}

SSAMappingInfo BuildSSAMapping(ge::AscNodeVisitor all_nodes) {
  SSAMappingInfo info;
  size_t topo_id = 0;

  for (auto node : all_nodes) {
    auto node_type = node->GetType();
    if (node_type == "Data") {
      info.data_node_names.insert(node->GetName());
    } else if (node_type != "Output" && node_type != "Workspace") {
      info.node_name_to_ssa_id[node->GetName()] = topo_id + 1;
      info.node_name_to_topo_id[node->GetName()] = topo_id;
      topo_id++;
    }
  }

  return info;
}

// =============================================================================
// VIEW 1: Loop Execution 内部辅助函数
// =============================================================================

namespace {

/**
 * @brief 获取 DataType 的字符串表示（完整类型名）
 */
static std::string GetDtypeString(ge::DataType dtype) {
  static const std::map<ge::DataType, const char *> kDtypeNames = {
      {ge::DT_FLOAT, "float32"}, {ge::DT_FLOAT16, "float16"}, {ge::DT_BF16, "bfloat16"},
      {ge::DT_INT8, "int8_t"}, {ge::DT_INT16, "int16_t"},
      {ge::DT_INT32, "int32_t"}, {ge::DT_INT64, "int64_t"},
      {ge::DT_UINT8, "uint8_t"}, {ge::DT_UINT16, "uint16_t"},
      {ge::DT_UINT32, "uint32_t"}, {ge::DT_UINT64, "uint64_t"},
      {ge::DT_BOOL, "bool"}, {ge::DT_DOUBLE, "float64"},
  };
  auto it = kDtypeNames.find(dtype);
  if (it != kDtypeNames.end()) {
    return it->second;
  }
  return ge::TypeUtils::DataTypeToSerialString(dtype);
}

/**
 * @brief 获取向量化轴的字符串表示
 */
static std::string GetVectorizedAxesStr(const ascir::Graph &graph, const ge::AscTensorAttr &attr,
                                        const std::map<ge::AxisId, std::string> &axis_id_to_name) {
  (void)graph;
  if (attr.vectorized_axis.empty()) {
    return "";
  }

  std::stringstream ss;
  ss << "vector<";

  for (size_t i = 0; i < attr.vectorized_axis.size(); ++i) {
    if (i > 0) ss << "x";

    auto axis_id = attr.vectorized_axis[i];

    // 检查是否为广播维度（vectorized_stride == 0）
    bool is_broadcast = false;
    if (i < attr.vectorized_strides.size()) {
      auto stride = attr.vectorized_strides[i];
      if (stride.GetExprType() == ge::ExprType::kExprConstantRation) {
        int64_t val = 0;
        if (stride.GetConstValue(val) && val == 0) {
          is_broadcast = true;
        }
      }
    }

    if (is_broadcast) {
      // 广播维度，大小为 1
      ss << "1";
    } else {
      // 非广播维度，从原始 repeats 中获取对应的大小
      // 找到 vectorized_axis[i] 在 attr.axis 中的位置
      size_t axis_idx = 0;
      for (; axis_idx < attr.axis.size(); ++axis_idx) {
        if (attr.axis[axis_idx] == axis_id) {
          break;
        }
      }

      // 获取对应的 repeat 值
      if (axis_idx < attr.repeats.size()) {
        auto repeat = attr.repeats[axis_idx];
        if (repeat.GetExprType() == ge::ExprType::kExprConstantRation) {
          // 常量值
          int64_t val = 0;
          if (repeat.GetConstValue(val)) {
            ss << val;
          } else {
            ss << "1";
          }
        } else {
          // 变量，使用 SymbolicUtils::ToString 输出表达式
          ss << ge::SymbolicUtils::ToString(repeat);
        }
      } else {
        // 找不到对应的 repeat，使用轴名
        auto it = axis_id_to_name.find(axis_id);
        if (it != axis_id_to_name.end()) {
          ss << it->second << "_size";
        } else {
          ss << "1";
        }
      }
    }
  }

  ss << "x";

  // 根据 dtype 输出类型
  static const std::map<ge::DataType, const char *> kDtypeSuffix = {
      {ge::DT_FLOAT, "f32"}, {ge::DT_FLOAT16, "f16"}, {ge::DT_BF16, "bf16"},
      {ge::DT_INT8, "i8"}, {ge::DT_INT16, "i16"},
      {ge::DT_INT32, "i32"}, {ge::DT_INT64, "i64"},
      {ge::DT_UINT8, "u8"}, {ge::DT_UINT16, "u16"},
      {ge::DT_UINT32, "u32"}, {ge::DT_UINT64, "u64"},
      {ge::DT_BOOL, "i1"}, {ge::DT_DOUBLE, "f64"},
  };
  auto it = kDtypeSuffix.find(attr.dtype);
  if (it != kDtypeSuffix.end()) {
    ss << it->second;
  } else {
    // 未知类型，显示位宽
    int32_t size_bytes = ge::GetSizeByDataType(attr.dtype);
    if (size_bytes > 0) {
      ss << (size_bytes * 8);
    } else {
      ss << "32";  // 默认值
    }

    // 从类型名判断是否有符号
    std::string type_name = ge::TypeUtils::DataTypeToSerialString(attr.dtype);
    if (type_name.find("UINT") != std::string::npos || type_name.find("uint") != std::string::npos) {
      ss << "u";
    } else if (type_name.find("INT") != std::string::npos || type_name.find("int") != std::string::npos ||
               type_name.find("BOOL") != std::string::npos) {
      ss << "i";
    } else {
      ss << "f";  // 默认为浮点
    }
  }

  ss << ">";
  return ss.str();
}

/**
 * @brief 获取 tensor 类型字符串（用于函数签名）
 */
static std::string GetTensorTypeStr(const ascir::Graph &graph, const ge::AscTensorAttr &attr,
                                    const std::map<ge::AxisId, std::string> &axis_id_to_name) {
  (void)graph;
  std::stringstream ss;

  // 数据类型 - 使用简写类型名
  static const std::map<ge::DataType, const char *> kShortDtypeNames = {
      {ge::DT_FLOAT, "f32"}, {ge::DT_FLOAT16, "f16"},
      {ge::DT_INT8, "i8"}, {ge::DT_INT16, "i16"},
      {ge::DT_INT32, "i32"}, {ge::DT_INT64, "i64"},
      {ge::DT_UINT8, "u8"}, {ge::DT_UINT16, "u16"},
      {ge::DT_UINT32, "u32"}, {ge::DT_UINT64, "u64"},
  };
  auto dtype = attr.dtype;
  std::string dtype_str;
  auto it = kShortDtypeNames.find(dtype);
  if (it != kShortDtypeNames.end()) {
    dtype_str = it->second;
  } else {
    // 使用完整类型名
    dtype_str = GetDtypeString(dtype);
  }

  ss << dtype_str << "[";

  // 形状
  for (size_t i = 0; i < attr.axis.size(); ++i) {
    if (i > 0) ss << ",";
    auto axis_id = attr.axis[i];

    // 如果是 repeats，输出大小
    if (i < attr.repeats.size()) {
      auto repeat = attr.repeats[i];
      if (repeat.GetExprType() == ge::ExprType::kExprConstantRation) {
        int64_t val = 0;
        if (repeat.GetConstValue(val)) {
          ss << val;
        } else {
          auto it = axis_id_to_name.find(axis_id);
          ss << (it != axis_id_to_name.end() ? it->second : "axis") << "_size";
        }
      } else {
        ss << ge::SymbolicUtils::ToString(repeat);
      }
    } else {
      auto it = axis_id_to_name.find(axis_id);
      ss << (it != axis_id_to_name.end() ? it->second : "axis") << "_size";
    }
  }

  ss << "]";
  return ss.str();
}

/**
 * @brief 格式化输入参数列表
 */
static std::string FormatInputParams(const std::vector<std::string> &input_names,
                                     const SSAMappingInfo &ssa_info) {
  std::stringstream ss;
  for (size_t i = 0; i < input_names.size(); ++i) {
    if (i > 0) ss << ", ";
    if (input_names[i] != "nil") {
      std::string input_name = input_names[i];
      // 去掉 .y 或 .y[index] 后缀
      size_t pos = input_name.find(".y");
      if (pos != std::string::npos) {
        input_name = input_name.substr(0, pos);
      }

      // 判断是 Data 节点还是中间节点
      if (ssa_info.IsDataNode(input_name)) {
        // Data 节点，使用节点名称
        ss << "%" << input_name;
      } else {
        // 中间节点，使用 SSA 编号
        size_t ssa_id = ssa_info.GetSsaId(input_name);
        if (ssa_id > 0) {
          ss << "%" << ssa_id;
        } else {
          ss << "%" << input_name;
        }
      }
    }
  }
  return ss.str();
}

/**
 * @brief 生成子图模式的循环执行视图
 */
static std::string DumpSubgraphLoopExecution(const ascir::Graph &graph,
                                             const std::map<ge::AxisId, std::string> &axis_id_to_name,
                                             const std::map<int64_t, ge::Axis::Type> &axis_id_to_type) {
  std::stringstream ss;

  auto all_nodes = graph.GetAllNodes();

  // 收集所有节点的 loop_axis（去重，按拓扑序）
  std::vector<int64_t> loop_axes_in_order;
  std::set<int64_t> seen_loop_axes;

  for (auto node : all_nodes) {
    auto node_type = node->GetType();
    if (node_type == "Data" || node_type == "Output" || node_type == "Workspace") {
      continue;
    }
    auto loop_axis = node->attr.sched.loop_axis;
    if (loop_axis >= 0 && seen_loop_axes.find(loop_axis) == seen_loop_axes.end()) {
      seen_loop_axes.insert(loop_axis);
      loop_axes_in_order.push_back(loop_axis);
    }
  }

  // 按轴类型排序 loop_axes_in_order
  std::sort(loop_axes_in_order.begin(), loop_axes_in_order.end(),
    [&axis_id_to_type](int64_t a, int64_t b) {
      int priority_a = GetAxisTypePriority(axis_id_to_type.at(a));
      int priority_b = GetAxisTypePriority(axis_id_to_type.at(b));
      if (priority_a != priority_b) {
        return priority_a < priority_b;
      }
      return a < b;
    });

  // 按 loop_axis 分组节点
  std::map<int64_t, std::vector<ge::AscNodePtr>> nodes_by_loop_axis;

  for (auto node : all_nodes) {
    auto node_type = node->GetType();
    if (node_type == "Data" || node_type == "Output" || node_type == "Workspace") {
      continue;
    }
    auto loop_axis = node->attr.sched.loop_axis;
    nodes_by_loop_axis[loop_axis].push_back(node);
  }

  // 建立 SSA 映射
  SSAMappingInfo ssa_info = BuildSSAMapping(all_nodes);

  // 生成嵌套循环，在每个循环内输出对应的节点
  std::set<int64_t> opened_loops;
  size_t current_depth = 0;

  for (auto axis_id : loop_axes_in_order) {
    // 打开循环
    ss << std::string(current_depth * kIndentSpaces, ' ')
       << "for %" << axis_id_to_name.at(axis_id) << " in " << axis_id_to_name.at(axis_id) << "_size {" << std::endl;
    opened_loops.insert(axis_id);
    current_depth++;

    // 输出 loop_axis = 当前轴的节点
    if (nodes_by_loop_axis.count(axis_id) > 0) {
      for (auto node : nodes_by_loop_axis[axis_id]) {
        std::string node_name = node->GetName();
        size_t topo_id = ssa_info.GetTopoId(node_name);
        auto node_type = node->GetType();

        ss << std::string(current_depth * kIndentSpaces, ' ') << "%" << (topo_id + 1)
           << " = ascir.ops." << node_type << "(";

        // 输入参数
        auto input_names = CollectInputNames(graph, node);
        ss << FormatInputParams(input_names, ssa_info);

        ss << ")";

        // 子图显示标量类型
        if (!node->outputs().empty()) {
          auto &output_attr = node->outputs()[0]->attr;
          ss << " → " << GetDtypeString(output_attr.dtype);
        }

        ss << "  # @" << node_name << " (topo_id=" << topo_id << ")" << std::endl;
      }
    }
  }

  // 闭合所有循环
  for (size_t i = 0; i < loop_axes_in_order.size(); ++i) {
    current_depth--;
    ss << std::string(current_depth * kIndentSpaces, ' ') << "}" << std::endl;
  }

  // 输出 loop_axis = -1 的节点（最外层）
  if (nodes_by_loop_axis.count(-1) > 0) {
    for (auto node : nodes_by_loop_axis[-1]) {
      std::string node_name = node->GetName();
      size_t topo_id = ssa_info.GetTopoId(node_name);
      auto node_type = node->GetType();

      ss << "  %" << (topo_id + 1) << " = ascir.ops." << node_type << "(";

      // 输入参数
      auto input_names = CollectInputNames(graph, node);
      ss << FormatInputParams(input_names, ssa_info);

      ss << ")";

      // 子图显示标量类型
      if (!node->outputs().empty()) {
        auto &output_attr = node->outputs()[0]->attr;
        ss << " → " << GetDtypeString(output_attr.dtype);
      }

      ss << "  # @" << node_name << " (topo_id=" << topo_id << ")" << std::endl;
    }
  }

  return ss.str();
}

} // namespace

// =============================================================================
// VIEW 1: Loop Execution
// =============================================================================

std::string DumpLoopExecutionView(const ascir::Graph &graph) {
  std::stringstream ss;

  // 检测是否为子图
  std::string graph_name = graph.GetName();
  bool is_subgraph = (graph_name.find("_VfSubgraph_") != std::string::npos ||
                      graph_name.find("_Subgraph_") != std::string::npos);

  // 收集所有 Data 和 Output 节点
  struct ParamInfo {
    std::string name;
    std::string type;
  };
  std::vector<ParamInfo> inputs;
  std::vector<ParamInfo> outputs;

  auto all_axis = graph.GetAllAxis();
  auto axis_id_to_name = BuildAxisIdToNameMap(all_axis);
  auto axis_id_to_type = BuildAxisIdToTypeMap(all_axis);

  auto all_nodes = graph.GetAllNodes();

  // 收集所有被向量化的轴
  std::set<int64_t> vectorized_axes;
  for (auto node : all_nodes) {
    auto node_type = node->GetType();
    if (node_type == "Data" || node_type == "Output") {
      continue;
    }
    if (!node->outputs().empty()) {
      auto &output_attr = node->outputs()[0]->attr;
      for (auto axis_id : output_attr.vectorized_axis) {
        vectorized_axes.insert(axis_id);
      }
    }
  }

  // 收集输入输出
  for (auto node : all_nodes) {
    auto node_type = node->GetType();
    if (node_type == "Data" || node_type == "Workspace") {
      if (!node->outputs().empty()) {
        auto &output_attr = node->outputs()[0]->attr;
        inputs.push_back({node->GetName(), GetTensorTypeStr(graph, output_attr, axis_id_to_name)});
      }
    } else if (node_type == "Output") {
      if (!node->outputs().empty()) {
        auto &output_attr = node->outputs()[0]->attr;
        outputs.push_back({node->GetName(), GetTensorTypeStr(graph, output_attr, axis_id_to_name)});
      }
    }
  }

  // 生成说明性注释
  ss << "# Original tensor shapes:" << std::endl;
  if (!inputs.empty()) {
    // 按类型分组输入
    std::map<std::string, std::vector<std::string>> inputs_by_type;
    for (auto &input : inputs) {
      // 转换类型格式: f32[...] -> float32[z0_size,z1_size]
      auto dtype = ExtractDtypeFromTensorType(input.type);
      auto axes = ExtractAxisListFromTensorType(input.type);
      std::string full_type = dtype + axes;
      inputs_by_type[full_type].push_back(input.name);
    }

    for (auto &entry : inputs_by_type) {
      ss << "#   ";
      for (size_t i = 0; i < entry.second.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << entry.second[i];
      }
      // 显示完整类型
      ss << ": " << ExtractDtypeFromTensorType(entry.first)
         << ExtractAxisListFromTensorType(entry.first) << std::endl;
    }
  }
  if (!outputs.empty()) {
    for (size_t i = 0; i < outputs.size(); ++i) {
      ss << "#   output: " << outputs[i].name << ": "
         << ExtractDtypeFromTensorType(outputs[i].type) << "[]" << std::endl;
    }
  }

  ss << "#" << std::endl;

  // 子图不显示 Tile/Block 分解
  if (!is_subgraph) {
    ss << "# Tile/Block decomposition:" << std::endl;

    // 收集所有涉及合并的轴（from包含多个父轴）
    std::set<int64_t> merged_axes;
    std::map<int64_t, std::vector<int64_t>> merge_children;  // 合并结果 -> 父轴列表
    for (auto &axis : all_axis) {
      if (!axis->from.empty() && axis->from.size() > 1) {
        merged_axes.insert(axis->id);
        for (auto from_id : axis->from) {
          merge_children[from_id].push_back(axis->id);
        }
      }
    }

    // 构建分解树并按树状图输出
    for (auto &axis : all_axis) {
      if (axis->type == ge::Axis::Type::kAxisTypeOriginal) {
        // 递归输出分解树
        // 格式: z1-┬->z1T-┬->z1TB
        //       │     └->z1Tb
        //       └->z1t
        // 合并用 ⋈ 表示: z0t-⋈->z0tz1
        struct TreeNode {
          ge::AxisPtr axis;
          bool is_merge;  // 是否是合并操作
          std::vector<TreeNode> children;
        };

        // 构建树结构
        std::function<TreeNode(const ge::AxisPtr&)> build_tree = [&](const ge::AxisPtr &current_axis) {
          TreeNode node;
          node.axis = current_axis;
          node.is_merge = merged_axes.count(current_axis->id) > 0;

          // 找到所有直接从 current_axis 分解或合并出来的轴
          std::vector<ge::AxisPtr> direct_derived;
          for (auto &target_axis : all_axis) {
            if (target_axis->id == current_axis->id) {
              continue;
            }
            if (!target_axis->from.empty()) {
              bool is_child = false;
              for (auto from_id : target_axis->from) {
                if (from_id == current_axis->id) {
                  is_child = true;
                  break;
                }
              }
              if (is_child) {
                direct_derived.push_back(target_axis);
              }
            }
          }

          // 按类型排序
          std::sort(direct_derived.begin(), direct_derived.end(),
            [](const ge::AxisPtr &a, const ge::AxisPtr &b) {
              return GetAxisTypePriority(a->type) < GetAxisTypePriority(b->type);
            });

          // 递归构建子树
          for (auto &derived : direct_derived) {
            node.children.push_back(build_tree(derived));
          }

          return node;
        };

        TreeNode root = build_tree(axis);

        // 检查是否有子节点
        if (root.children.empty()) {
          ss << "#   " << axis->name << ": original (no tiling)" << std::endl;
          continue;
        }

        // 递归输出树
        std::function<void(const TreeNode&, const std::string&, const std::string&)> print_tree =
          [&](const TreeNode &node, const std::string &prefix, const std::string &child_prefix) {
            ss << "#   " << prefix << node.axis->name;

            if (node.children.empty()) {
              // 如果是合并节点但没子节点，添加标记
              if (node.is_merge) {
                ss << " ⋈";
              }
              ss << std::endl;
              return;
            }

            // 判断是否是合并操作
            if (node.is_merge) {
              ss << "-⋈" << std::endl;
            } else {
              ss << "-" << std::endl;
            }

            for (size_t i = 0; i < node.children.size(); ++i) {
              bool is_last = (i == node.children.size() - 1);

              // 根据是否合并选择不同的连接符
              std::string connector;
              if (node.is_merge) {
                connector = is_last ? "└->" : "┬->";
              } else {
                connector = is_last ? "└->" : "┬->";
              }

              std::string next_prefix = child_prefix + "   " + connector;
              std::string next_child_prefix = child_prefix + (is_last ? "    " : "│   ");
              print_tree(node.children[i], next_prefix, next_child_prefix);
            }
          };

        print_tree(root, "", "");
      }
    }

    ss << "#" << std::endl;
  }

  // 生成函数签名
  ss << "func @" << graph.GetName() << "(";
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i > 0) ss << ", ";
    ss << "%" << inputs[i].name << ": " << inputs[i].type;
  }
  ss << ") -> ";
  if (!outputs.empty()) {
    if (outputs.size() > 1) {
      ss << "(";
      for (size_t i = 0; i < outputs.size(); ++i) {
        if (i > 0) ss << ", ";
        // 显示标量类型: float16[]
        ss << ExtractDtypeFromTensorType(outputs[i].type) << "[]";
      }
      ss << ")";
    } else {
      ss << ExtractDtypeFromTensorType(outputs[0].type) << "[]";
    }
  } else {
    ss << "()";
  }
  ss << " {" << std::endl;

  if (is_subgraph) {
    // 子图模式
    ss << DumpSubgraphLoopExecution(graph, axis_id_to_name, axis_id_to_type);
  } else {
    // 非子图模式：按照 loop_axis 分层输出节点
    std::set<int64_t> all_loop_axes;  // 所有需要循环的轴
    bool has_loop_axis = false;  // 是否有节点设置了 loop_axis

    // 先检查是否有节点设置了 loop_axis
    for (auto node : all_nodes) {
      auto node_type = node->GetType();
      if (node_type == "Data" || node_type == "Output") {
        continue;
      }
      auto loop_axis = node->attr.sched.loop_axis;
      if (loop_axis >= 0) {
        has_loop_axis = true;
        break;
      }
    }

    if (has_loop_axis) {
      // 有 loop_axis 的情况：按 loop_axis 收集循环轴
      for (auto node : all_nodes) {
        auto node_type = node->GetType();
        if (node_type == "Data" || node_type == "Output") {
          continue;
        }

        auto loop_axis = node->attr.sched.loop_axis;
        // 收集从 axis 外层到 loop_axis 的所有轴
        if (loop_axis >= 0) {
          auto &axis_list = node->attr.sched.axis;
          for (auto axis_id : axis_list) {
            if (axis_id == loop_axis) {
              break;  // 到 loop_axis 为止
            }
            // 排除向量化轴
            if (vectorized_axes.count(axis_id) == 0) {
              all_loop_axes.insert(axis_id);
            }
          }
          // loop_axis 本身也要生成循环（如果不是向量化轴）
          if (vectorized_axes.count(loop_axis) == 0) {
            all_loop_axes.insert(loop_axis);
          }
        }
      }
    } else {
      // 没有 loop_axis 的情况：为所有非向量化轴生成循环
      // 收集所有节点使用的轴
      for (auto node : all_nodes) {
        auto node_type = node->GetType();
        if (node_type == "Data" || node_type == "Output") {
          continue;
        }

        auto &axis_list = node->attr.sched.axis;
        for (auto axis_id : axis_list) {
          // 排除向量化轴
          if (vectorized_axes.count(axis_id) == 0) {
            all_loop_axes.insert(axis_id);
          }
        }
      }
    }

    // 排序循环轴：按轴类型嵌套关系
    std::vector<int64_t> sorted_loop_axes(all_loop_axes.begin(), all_loop_axes.end());
    std::sort(sorted_loop_axes.begin(), sorted_loop_axes.end(),
      [&axis_id_to_type](int64_t a, int64_t b) {
        int priority_a = GetAxisTypePriority(axis_id_to_type.at(a));
        int priority_b = GetAxisTypePriority(axis_id_to_type.at(b));
        if (priority_a != priority_b) {
          return priority_a < priority_b;
        }
        return a < b;
      });

    // 建立 loop_axis 到深度的映射
    std::map<int64_t, size_t> loop_axis_to_depth;
    for (size_t i = 0; i < sorted_loop_axes.size(); ++i) {
      loop_axis_to_depth[sorted_loop_axes[i]] = i + 1;  // 深度从 1 开始
    }

    // 建立 SSA 映射
    SSAMappingInfo ssa_info = BuildSSAMapping(all_nodes);

    // 按拓扑序遍历节点，动态打开/关闭循环
    std::set<int64_t> opened_loops;
    size_t current_depth = 0;

    for (auto node : all_nodes) {
      auto node_type = node->GetType();
      if (node_type == "Data" || node_type == "Output" || node_type == "Workspace") {
        continue;
      }

      std::string node_name = node->GetName();
      auto loop_axis = node->attr.sched.loop_axis;

      // Scalar 节点是编译时常量，不影响循环结构
      bool is_scalar = (node_type == "Scalar");

      // 确定这个节点应该在哪个深度
      size_t target_depth = 0;
      if (is_scalar) {
        // Scalar 节点保持当前循环深度
        target_depth = current_depth;
      } else if (has_loop_axis) {
        // 有 loop_axis 的情况：按 loop_axis 确定深度
        if (loop_axis >= 0 && loop_axis_to_depth.count(loop_axis) > 0) {
          target_depth = loop_axis_to_depth[loop_axis];
        }
      } else {
        // 没有 loop_axis 的情况：所有节点都在最深的循环层级
        target_depth = sorted_loop_axes.size();
      }

      // 关闭不需要的循环
      while (current_depth > target_depth) {
        current_depth--;
        ss << std::string(current_depth * kIndentSpaces, ' ') << "}" << std::endl;
        // 移除最内层的循环
        if (!opened_loops.empty()) {
          auto it = opened_loops.end();
          it--;
          opened_loops.erase(it);
        }
      }

      // 打开需要的循环
      for (auto axis_id : sorted_loop_axes) {
        if (opened_loops.count(axis_id) == 0) {
          if (loop_axis_to_depth[axis_id] <= target_depth) {
            ss << std::string(current_depth * kIndentSpaces, ' ')
               << "for %" << axis_id_to_name[axis_id] << " in " << axis_id_to_name[axis_id] << "_size {" << std::endl;
            opened_loops.insert(axis_id);
            current_depth++;
          }
        }
        if (current_depth >= target_depth) {
          break;
        }
      }

      // 输出节点
      size_t topo_id = ssa_info.GetTopoId(node_name);

      // Scalar 节点特殊处理：直接输出字面量
      if (is_scalar) {
        ss << std::string(current_depth * kIndentSpaces, ' ') << "%" << (topo_id + 1) << " = ";
        if (node->attr.ir_attr != nullptr) {
          std::string scalar_value;
          if (node->attr.ir_attr->GetAttrValue("value", scalar_value) == ge::GRAPH_SUCCESS) {
            ss << scalar_value << "f";
          } else {
            ss << "0.0f";  // 默认值
          }
        } else {
          ss << "0.0f";  // 默认值
        }
        ss << "  # @" << node_name << " (topo_id=" << topo_id << ")" << std::endl;
        continue;  // 跳过后续通用处理
      }

      // 非Scalar节点的通用处理
      ss << std::string(current_depth * kIndentSpaces, ' ') << "%" << (topo_id + 1)
         << " = ascir.ops." << node_type << "(";

      // 输入参数 - Data 节点使用名称，中间节点使用 SSA 编号
      auto input_names = CollectInputNames(graph, node);
      ss << FormatInputParams(input_names, ssa_info);

      ss << ")";

      // 类型转换
      if (!node->outputs().empty()) {
        auto &output_attr = node->outputs()[0]->attr;
        auto vectorized_str = GetVectorizedAxesStr(graph, output_attr, axis_id_to_name);

        if (!vectorized_str.empty()) {
          ss << " → " << vectorized_str;
        } else {
          // 输出标量类型
          ss << " → " << GetDtypeString(output_attr.dtype);
        }
      }

      ss << "  # @" << node_name << " (topo_id=" << topo_id << ")" << std::endl;
    }

    // 闭合所有剩余循环
    while (current_depth > 0) {
      current_depth--;
      ss << std::string(current_depth * kIndentSpaces, ' ') << "}" << std::endl;
    }
  }

  // 返回值
  if (!outputs.empty()) {
    ss << "  return %" << outputs[0].name << std::endl;
  }

  ss << "}" << std::endl;

  return ss.str();
}

// =============================================================================
// VIEW 2: Graph Structure
// =============================================================================

namespace {

/**
 * @brief 输出形状信息 (axis, repeats, strides)
 */
static std::stringstream &OutputShapeStr(std::stringstream &ss, const ascir::Graph &graph,
                                         const ge::AscTensorAttr &output_attr,
                                         const std::map<ge::AxisId, std::string> &axis_id_to_name) {
  (void)graph;
  // 输出 axis 列表
  if (!output_attr.axis.empty()) {
    ss << std::string(kPropertyIndent, ' ') << ".axis = {";
    for (size_t i = 0; i < output_attr.axis.size(); ++i) {
      if (i > 0) ss << ", ";
      auto it = axis_id_to_name.find(output_attr.axis[i]);
      ss << (it != axis_id_to_name.end() ? it->second : "unknown");
    }
    ss << "}" << std::endl;
  }

  // 输出 repeats
  if (!output_attr.repeats.empty()) {
    ss << std::string(kPropertyIndent, ' ') << ".repeats = (";
    for (size_t i = 0; i < output_attr.repeats.size(); ++i) {
      if (i > 0) ss << ", ";
      ss << ge::SymbolicUtils::ToString(output_attr.repeats[i]);
    }
    ss << ")" << std::endl;
  }

  // 输出 strides
  if (!output_attr.strides.empty()) {
    ss << std::string(kPropertyIndent, ' ') << ".strides = (";
    for (size_t i = 0; i < output_attr.strides.size(); ++i) {
      if (i > 0) ss << ", ";
      ss << ge::SymbolicUtils::ToString(output_attr.strides[i]);
    }
    ss << ")" << std::endl;
  }

  return ss;
}

/**
 * @brief 输出 vectorized 信息
 */
static std::stringstream &OutputVectorizedStr(std::stringstream &ss, const ascir::Graph &graph,
                                              const ge::AscTensorAttr &output_attr,
                                              const std::map<ge::AxisId, std::string> &axis_id_to_name) {
  (void)graph;
  if (!output_attr.vectorized_axis.empty()) {
    ss << std::string(kPropertyIndent, ' ') << ".vectorized = {";
    for (size_t i = 0; i < output_attr.vectorized_axis.size(); ++i) {
      if (i > 0) ss << ", ";
      auto it = axis_id_to_name.find(output_attr.vectorized_axis[i]);
      std::string axis_name = (it != axis_id_to_name.end()) ? it->second : "unknown";
      ss << axis_name << ":";
      if (i < output_attr.vectorized_strides.size()) {
        ss << ge::SymbolicUtils::ToString(output_attr.vectorized_strides[i]);
      }
    }
    ss << "}" << std::endl;
  }
  return ss;
}

/**
 * @brief 输出内存信息
 */
static std::stringstream &OutputMemStr(std::stringstream &ss, const ge::AscTensorAttr &output_attr, bool verbose) {
  if (!verbose && (output_attr.mem.alloc_type != ge::AllocType::kAllocTypeQueue) &&
      (output_attr.mem.alloc_type != ge::AllocType::kAllocTypeBuffer)) {
    return ss;
  }

  // 获取 position 字符串
  std::string pos_str;
  switch (output_attr.mem.position) {
    case ge::Position::kPositionVecIn:
      pos_str = "VECIN";
      break;
    case ge::Position::kPositionVecCalc:
      pos_str = "VECCALC";
      break;
    case ge::Position::kPositionVecOut:
      pos_str = "VECOUT";
      break;
    case ge::Position::kPositionGM:
      pos_str = "GM";
      break;
    default:
      pos_str = "UNKNOWN";
      break;
  }

  // 获取硬件类型字符串
  std::string hardware_str;
  switch (output_attr.mem.hardware) {
    case ge::MemHardware::kMemHardwareGM:
      hardware_str = "GM";
      break;
    case ge::MemHardware::kMemHardwareUB:
      hardware_str = "UB";
      break;
    default:
      hardware_str = "UNKNOWN";
      break;
  }

  ss << std::string(kPropertyIndent, ' ') << ".mem = " << hardware_str << "[";

  if (output_attr.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
    const auto &que = output_attr.que;
    if (output_attr.mem.tensor_id != ge::kIdNone) {
      ss << "tensor_id=" << output_attr.mem.tensor_id << ", ";
    }
    ss << "que_id=" << que.id;
    if (output_attr.mem.reuse_id >= 0) {
      ss << ", reuse_id=" << output_attr.mem.reuse_id;
    }
    ss << ", depth=" << que.depth << ", pos=" << pos_str;
  } else if (output_attr.mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
    if (output_attr.mem.tensor_id != ge::kIdNone) {
      ss << "tensor_id=" << output_attr.mem.tensor_id << ", ";
    }
    ss << "buf_id=" << output_attr.buf.id;
    if (output_attr.mem.reuse_id >= 0) {
      ss << ", reuse_id=" << output_attr.mem.reuse_id;
    }
    ss << ", pos=" << pos_str;
  } else {
    if (output_attr.mem.tensor_id != ge::kIdNone) {
      ss << "tensor_id=" << output_attr.mem.tensor_id << ", ";
    }
    ss << "pos=" << pos_str;
  }

  ss << "]" << std::endl;

  return ss;
}

} // namespace

std::string DumpGraphStructureView(const ascir::Graph &graph, bool verbose, bool is_subgraph) {
  std::stringstream ss;

  // Header
  ss << "Graph: " << graph.GetName() << std::endl;

  // Sizes
  ss << "Sizes:" << std::endl;
  auto all_size_var = graph.GetAllSizeVar();
  for (const auto &size_var : all_size_var) {
    if (size_var->expr.GetExprType() == ge::ExprType::kExprVariable) {
      ss << "  " << size_var->expr.Str().get() << ": VAR" << std::endl;
    } else {
      ss << "  " << size_var->name << ": " << ge::SymbolicUtils::ToString(size_var->expr) << std::endl;
    }
  }

  // Axis
  ss << std::endl << "Axis:" << std::endl;
  auto all_axis = graph.GetAllAxis();
  auto axis_id_to_name = BuildAxisIdToNameMap(all_axis);

  for (auto &axis : all_axis) {
    ss << "  " << axis->name << "(" << axis->id << ") : ";
    ss << GetAxisTypeSuffix(axis->type);
    ss <<", size:"<< ge::SymbolicUtils::ToString(axis->size) << ", ";

    if (!axis->from.empty()) {
      ss << ", from: {";
      for (size_t i = 0; i < axis->from.size(); ++i) {
        if (i > 0) ss << ", ";
        auto it = axis_id_to_name.find(axis->from[i]);
        ss << (it != axis_id_to_name.end() ? it->second : "unknown");
      }
      ss << "}";
    }

    ss << std::endl;
  }

  // Nodes
  ss << std::endl << "Nodes:" << std::endl;
  auto all_nodes = graph.GetAllNodes();
  size_t idx = 0UL;

  for (auto node : all_nodes) {
    // 节点名和类型
    ss << "  [" << idx++ << "] " << node->GetName() << " : ascir.ops." << node->GetType() << std::endl;

    auto node_type = node->GetType();

    // 输出节点属性（只输出非空属性）
    if (!node->attr.sched.axis.empty()) {
      ss << std::string(kPropertyIndent, ' ') << ".axis = {";
      for (size_t i = 0; i < node->attr.sched.axis.size(); ++i) {
        if (i > 0) ss << ", ";
        auto it = axis_id_to_name.find(node->attr.sched.axis[i]);
        ss << (it != axis_id_to_name.end() ? it->second : "unknown");
      }
      ss << "}" << std::endl;
    }

    if (node->attr.sched.loop_axis >= 0) {
      auto it = axis_id_to_name.find(node->attr.sched.loop_axis);
      ss << std::string(kPropertyIndent, ' ') << ".loop_axis = "
         << (it != axis_id_to_name.end() ? it->second : "unknown") << std::endl;
    }

    // Node sched exec_condition (只显示非默认值)
    if (node->attr.sched.exec_condition != ge::ExecuteCondition::kNoCache) {
      static const std::map<ge::ExecuteCondition, std::string> kExecConditionToStr = {
        {ge::ExecuteCondition::kNoCache, "no_cache"},
        {ge::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis, "cache_block_split_fused_brc_axis"},
        {ge::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis, "cache_block_split_origin_brc_axis"},
        {ge::ExecuteCondition::kConditionInvalid, "invalid"}
      };
      auto it = kExecConditionToStr.find(node->attr.sched.exec_condition);
      ss << std::string(kPropertyIndent, ' ') << ".exec_condition = "
         << (it != kExecConditionToStr.end() ? it->second : "unknown") << std::endl;
    }

    // 节点输入
    auto input_names = CollectInputNames(graph, node);
    if (!input_names.empty()) {
      bool all_nil = true;
      for (const auto &name : input_names) {
        if (name != "nil") {
          all_nil = false;
          break;
        }
      }
      if (!all_nil) {
        ss << std::string(kPropertyIndent, ' ') << ".x = {";
        for (size_t i = 0; i < input_names.size(); ++i) {
          if (i > 0) ss << ", ";
          if (input_names[i] != "nil") {
            ss << input_names[i];
          }
        }
        ss << "}" << std::endl;
      }
    }

    // 节点输出 - 统一格式，只输出一次
    if (!is_subgraph || node_type == "Data" || node_type == "Output") {
      for (size_t i = 0; i < node->outputs().size(); ++i) {
        auto &output_attr = node->outputs()[i]->attr;

        // 输出 tensor 类型
        ss << std::string(kPropertyIndent, ' ') << ".y: " << GetDtypeString(output_attr.dtype) << std::endl;

        // 输出形状、向量化信息
        OutputShapeStr(ss, graph, output_attr, axis_id_to_name);
        OutputVectorizedStr(ss, graph, output_attr, axis_id_to_name);

        // mem 信息 - 仅非子图显示
        if (!is_subgraph) {
          OutputMemStr(ss, output_attr, verbose);
        }
      }
    }
  }

  return ss.str();
}

// =============================================================================
// VIEW 3: Memory Layout
// =============================================================================

std::string DumpMemoryLayoutView(const ascir::Graph &graph, bool verbose) {
  // VIEW3 默认不显示，需要 verbose=true 才显示
  if (!verbose) {
    return "";
  }

  std::stringstream ss;

  // 收集内存信息
  struct QueueNodeInfo {
    size_t topo_id;
    std::string node_name;
    int reuse_id;
  };
  struct QueueInfo {
    int que_id;
    int depth;
    std::string position;
    std::vector<QueueNodeInfo> nodes;
  };
  struct BufferNodeInfo {
    size_t topo_id;
    std::string node_name;
  };
  struct BufferInfo {
    int buf_id;
    std::vector<BufferNodeInfo> nodes;
  };

  std::map<int, QueueInfo> queues;   // que_id -> info
  std::map<int, BufferInfo> buffers;  // buf_id -> info

  auto all_nodes = graph.GetAllNodes();
  size_t topo_id = 0;

  for (auto node : all_nodes) {
    auto node_type = node->GetType();
    if (node_type == "Data" || node_type == "Output" || node_type == "Workspace") {
      continue;
    }

    if (!node->outputs().empty()) {
      auto &output_attr = node->outputs()[0]->attr;
      auto &mem = output_attr.mem;

      // 处理 Queue 类型的内存
      if (mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
        int que_id = output_attr.que.id;
        if (queues.find(que_id) == queues.end()) {
          QueueInfo info;
          info.que_id = que_id;
          info.depth = output_attr.que.depth;

          // 获取 position 字符串
          switch (mem.position) {
            case ge::Position::kPositionVecIn:
              info.position = "TPosition::VECIN";
              break;
            case ge::Position::kPositionVecCalc:
              info.position = "TPosition::VECCALC";
              break;
            case ge::Position::kPositionVecOut:
              info.position = "TPosition::VECOUT";
              break;
            default:
              info.position = "TPosition::GM";
              break;
          }

          queues[que_id] = info;
        }
        queues[que_id].nodes.push_back({topo_id, node->GetName(), static_cast<int>(mem.reuse_id)});
      }
      // 处理 Buffer 类型的内存
      else if (mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
        int buf_id = output_attr.buf.id;
        if (buffers.find(buf_id) == buffers.end()) {
          BufferInfo info;
          info.buf_id = buf_id;
          buffers[buf_id] = info;
        }
        buffers[buf_id].nodes.push_back({topo_id, node->GetName()});
      }
    }
    topo_id++;
  }

  // 输出 Queues 部分
  ss << "# Queues (" << queues.size() << " queues)" << std::endl;
  ss << std::endl;

  for (auto &entry : queues) {
    auto &info = entry.second;
    ss << "Queue " << info.que_id << " [" << info.position << ", depth=" << info.depth << "]:" << std::endl;

    // 按 reuse_id 分组，同一组的节点放在同一行
    std::map<int, std::vector<QueueNodeInfo>> reuse_groups;
    for (auto &node_info : info.nodes) {
      reuse_groups[node_info.reuse_id].push_back(node_info);
    }

    // 输出每个 reuse 组
    for (auto &reuse_entry : reuse_groups) {
      auto &nodes = reuse_entry.second;
      ss << "  ";
      for (size_t i = 0; i < nodes.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << "[" << nodes[i].topo_id << "] " << nodes[i].node_name << ".y";
      }
      ss << std::endl;
    }
    ss << std::endl;
  }

  // 输出 Buffers 部分
  ss << "# Buffers (" << buffers.size() << " buffers)" << std::endl;
  ss << std::endl;

  for (auto &entry : buffers) {
    auto &info = entry.second;
    ss << "Buffer " << info.buf_id << ":" << std::endl;

    // 按 topo_id 排序
    std::sort(info.nodes.begin(), info.nodes.end(),
      [](const BufferNodeInfo &a, const BufferNodeInfo &b) {
        return a.topo_id < b.topo_id;
      });

    for (auto &node_info : info.nodes) {
      ss << "  [" << node_info.topo_id << "] " << node_info.node_name << ".y" << std::endl;
    }
    ss << std::endl;
  }

  return ss.str();
}

// =============================================================================
// 主入口函数
// =============================================================================

std::string DumpGraphText(const ascir::Graph &graph, bool verbose, bool is_subgraph) {
  std::stringstream ss;

  // Header
  ss << "================================================================================" << std::endl;
  ss << "Graph: " << graph.GetName() << std::endl;
  ss << "================================================================================" << std::endl;
  ss << std::endl;

  // VIEW 1: Loop Execution
  ss << "--------------------------------------------------------------------------------" << std::endl;
  ss << "VIEW 1: Loop Execution" << std::endl;
  ss << "--------------------------------------------------------------------------------" << std::endl;
  ss << DumpLoopExecutionView(graph);
  ss << std::endl;

  // VIEW 2: Graph Structure
  ss << "--------------------------------------------------------------------------------" << std::endl;
  ss << "VIEW 2: Graph Structure" << std::endl;
  ss << "--------------------------------------------------------------------------------" << std::endl;
  ss << DumpGraphStructureView(graph, verbose, is_subgraph);
  ss << std::endl;

  // VIEW 3: Memory Layout (子图不显示，非子图仅在 verbose=true 时显示)
  if (!is_subgraph) {
    auto memory_layout = DumpMemoryLayoutView(graph, verbose);
    if (!memory_layout.empty()) {
      ss << "--------------------------------------------------------------------------------" << std::endl;
      ss << "VIEW 3: Memory Layout" << std::endl;
      ss << "--------------------------------------------------------------------------------" << std::endl;
      ss << memory_layout;
      ss << std::endl;
    }
  }

  ss << "================================================================================" << std::endl;
  ss << "End of Dump" << std::endl;
  ss << "================================================================================" << std::endl;

  return ss.str();
}

} // namespace dumper
} // namespace ascir
