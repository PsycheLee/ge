/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_GRAPH_TXT_DUMPER_H
#define ASCENDC_GRAPH_TXT_DUMPER_H

#include <string>
#include <map>
#include <set>
#include <vector>
#include "ascir.h"

namespace ascir {
namespace dumper {

// =============================================================================
// 常量定义
// =============================================================================
constexpr size_t kIndentSpaces = 2;       // 循环缩进空格数
constexpr size_t kPropertyIndent = 8;     // 属性缩进空格数 (VIEW 2)
constexpr size_t kNodeIndent = 4;         // 节点缩进空格数

// =============================================================================
// 工具函数
// =============================================================================

/**
 * @brief 获取轴类型的优先级（用于排序）
 * @param type 轴类型
 * @return 优先级值，越小越外层
 */
int GetAxisTypePriority(ge::Axis::Type type);

/**
 * @brief 获取轴类型对应的字符串后缀
 * @param type 轴类型
 * @return 类型字符串 (如 "TILE_OUT", "BLOCK_IN")
 */
std::string GetAxisTypeSuffix(ge::Axis::Type type);

/**
 * @brief 构建 axis_id 到 axis_name 的映射
 * @param axes 所有轴列表
 * @return axis_id -> axis_name 的映射表
 */
std::map<ge::AxisId, std::string> BuildAxisIdToNameMap(const std::vector<ge::AxisPtr> &axes);

/**
 * @brief 构建 axis_id 到 axis_type 的映射
 * @param axes 所有轴列表
 * @return axis_id -> axis_type 的映射表
 */
std::map<int64_t, ge::Axis::Type> BuildAxisIdToTypeMap(const std::vector<ge::AxisPtr> &axes);

/**
 * @brief 从 tensor 类型字符串中提取 dtype
 * @param tensor_type tensor 类型字符串 (如 "f32[...]")
 * @return 完整的 dtype 名称 (如 "float32")
 */
std::string ExtractDtypeFromTensorType(const std::string &tensor_type);

/**
 * @brief 从 tensor 类型字符串中提取 axis 列表
 * @param tensor_type tensor 类型字符串 (如 "f32[...]")
 * @return axis 列表部分 (如 "[...]")
 */
std::string ExtractAxisListFromTensorType(const std::string &tensor_type);

/**
 * @brief 收集节点的输入名称列表
 * @param graph 图对象
 * @param node 节点对象
 * @return 输入名称列表
 */
std::vector<std::string> CollectInputNames(const ascir::Graph &graph, const ge::AscNodePtr &node);

// =============================================================================
// SSA 映射结构
// =============================================================================

/**
 * @brief SSA 编号映射信息
 */
struct SSAMappingInfo {
  std::map<std::string, size_t> node_name_to_ssa_id;  // 节点名 -> SSA 编号
  std::set<std::string> data_node_names;              // Data 节点名称集合
  std::map<std::string, size_t> node_name_to_topo_id; // 节点名 -> topo_id

  /**
   * @brief 获取节点的 SSA 编号
   * @param node_name 节点名称
   * @return SSA 编号，如果找不到返回 0
   */
  size_t GetSsaId(const std::string &node_name) const {
    auto it = node_name_to_ssa_id.find(node_name);
    return (it != node_name_to_ssa_id.end()) ? it->second : 0;
  }

  /**
   * @brief 获取节点的 topo_id
   * @param node_name 节点名称
   * @return topo_id，如果找不到返回 0
   */
  size_t GetTopoId(const std::string &node_name) const {
    auto it = node_name_to_topo_id.find(node_name);
    return (it != node_name_to_topo_id.end()) ? it->second : 0;
  }

  /**
   * @brief 判断是否为 Data 节点
   * @param node_name 节点名称
   * @return 如果是 Data 节点返回 true
   */
  bool IsDataNode(const std::string &node_name) const {
    return data_node_names.count(node_name) > 0;
  }
};

/**
 * @brief 构建 SSA 映射信息
 * @param all_nodes 所有节点列表
 * @return SSA 映射信息
 */
SSAMappingInfo BuildSSAMapping(ge::AscNodeVisitor all_nodes);

// =============================================================================
// VIEW 1: Loop Execution
// =============================================================================

/**
 * @brief 生成 VIEW 1: Loop Execution 的文本
 * @param graph 图对象
 * @return VIEW 1 的文本内容
 */
std::string DumpLoopExecutionView(const ascir::Graph &graph);

// =============================================================================
// VIEW 2: Graph Structure
// =============================================================================

/**
 * @brief 生成 VIEW 2: Graph Structure 的文本
 * @param graph 图对象
 * @param verbose 是否显示详细信息
 * @param is_subgraph 是否为子图
 * @return VIEW 2 的文本内容
 */
std::string DumpGraphStructureView(const ascir::Graph &graph, bool verbose, bool is_subgraph);

// =============================================================================
// VIEW 3: Memory Layout
// =============================================================================

/**
 * @brief 生成 VIEW 3: Memory Layout 的文本
 * @param graph 图对象
 * @param verbose 是否显示详细信息
 * @return VIEW 3 的文本内容
 */
std::string DumpMemoryLayoutView(const ascir::Graph &graph, bool verbose);

// =============================================================================
// 主入口函数
// =============================================================================

/**
 * @brief 生成完整的图转储文本（包含三个 VIEW）
 * @param graph 图对象
 * @param verbose 是否显示详细信息
 * @param is_subgraph 是否为子图
 * @return 完整的转储文本
 */
std::string DumpGraphText(const ascir::Graph &graph, bool verbose = false, bool is_subgraph = false);

} // namespace dumper
} // namespace ascir

#endif // ASCENDC_GRAPH_TXT_DUMPER_H
