/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_LOWERING_LOWERING_UTILS_H_
#define AUTOFUSE_LOWERING_LOWERING_UTILS_H_
#include <vector>
#include <set>
#include <string>
#include <ostream>
#include <unordered_map>
#include <utility>
#include "graph/node.h"
#include "graph/utils/op_desc_utils.h"
#include "asc_lowerer/asc_overrides.h"
#include "asc_lowerer/kernel_box.h"
#include "utils/auto_fuse_config.h"


namespace ge {
struct LoweringConfig {
  size_t max_loop_ops = 64U;
  size_t max_loop_loads = 4U;
  size_t max_buffer_readers = 4U;
};


class LoweringUtils {
 public:
  static void PrintReadableAscGraph(const AscGraph &asc_graph);

  // user core num utils
  static bool IsAnyKernelBoxOversize(std::vector<loop::KernelBox> &kernel_boxes, const LoweringConfig &config);
  
  static bool IsNodeCoreNumDif(const NodePtr &node);
  
  static graphStatus SetAttrCoreNum(OpDescPtr &asc_desc, loop::KernelBox &kernel_box);

  // dfx utils, for reconstruct the original graph for each ascbackend
  static std::string GetConstructDumpGraphName(const NodePtr &node);

  static graphStatus GetOriginToReplaced(const Node *const &node, const ComputeGraphPtr &graph,
                                         std::map<const OutDataAnchor *, OutDataAnchorPtr> &origin_to_replaced);

  // graph utils, for replace ascbackend node
  static graphStatus AddDataEdgesForAscNode(const NodePtr &asc_node, const std::vector<const OutDataAnchor *> &inputs,
                                            ge::OutDataAnchor *origin_output, std::set<const ge::Node *> &used_in_nodes);
  
  static graphStatus GetUnusedInNodes(loop::KernelBox &kernel_box, const std::set<const ge::Node *> &used_in_nodes,
                                      std::set<NodePtr> &unused_in_nodes);
  
  static graphStatus MoveControlEdges(const NodePtr &src, const NodePtr &dst);

  static graphStatus AssembleConcreteEdges(loop::KernelBox &kernel_box, AutoFuseAttrs &fuse_attrs,
                                           const std::vector<const ge::OutDataAnchor *> &origin_inputs);
  
  static graphStatus CheckSpecialFuseType(loop::KernelBox &kernel_box, std::shared_ptr<ge::loop::AscOverrides> &asc_graph);

  static graphStatus SetStreamLabelForOpDesc(loop::KernelBox &kernel_box, OpDescPtr &asc_desc);
};

/**
 * @brief 全局图节点融合原因存储工具类
 * 核心流程（按Graph逐个处理）：
 * 1. 开始处理单个Graph（设置当前Graph名称）
 * 2. 按顺序存储该Graph下的所有Node（NodeName + NodeType）
 * 3. 任意时机存储部分Node的不能融合原因（仅关联Node，无需Graph）
 * 4. 汇总：仅展示该Graph下「已存储原因」的Node（Name + Type + Reason）
 * 5. 切换到下一个Graph，重复1-4
 */
class GraphFusionReasonStore {
public:
    // ====================== 1. Graph 处理控制接口 ======================
    /**
     * @brief 开始处理单个Graph（设置当前操作的Graph名称，自动初始化该Graph的Node列表）
     * @param graph_name 要处理的Graph名称
     */
    static void startProcessGraph(const std::string& graph_name);

    /**
     * @brief 结束当前Graph的处理（可选，仅用于标记，不影响数据存储）
     */
    static void endProcessGraph();

    // ====================== 2. 当前Graph的Node-Type 存储接口 ======================
    /**
     * @brief 按顺序存储当前Graph下的单个Node（Name + Type）
     * @param node_name 节点名称
     * @param node_type 节点类型（如conv/add/concat等）
     */
    static void addCurrentGraphNode(const std::string& node_name, const std::string& node_type);

    /**
     * @brief 批量存储当前Graph下的多个Node（按顺序）
     * @param nodes 节点列表：pair<node_name, node_type>
     */
    static void batchAddCurrentGraphNodes(const std::vector<std::pair<std::string, std::string>>& nodes);

    // ====================== 3. Node 不能融合原因存储接口（全局，任意时机调用） ======================
    /**
     * @brief 存储单个Node的不能融合原因（仅关联NodeName，无需关联Graph）
     * @param node_name 节点名称
     * @param reason 不能融合的原因（空字符串忽略）
     */
    static void storeNodeFusionReason(const std::string& node_name, const std::string& reason);

    /**
     * @brief 批量存储多个Node的不能融合原因
     * @param node_reasons key:node_name, value:fusion_reason
     */
    static void batchStoreNodeFusionReasons(const std::unordered_map<std::string, std::string>& node_reasons);

    // ====================== 4. 结果汇总/展示接口（仅展示有原因的Node） ======================
    /**
     * @brief 展示指定Graph下「有不能融合原因」的Node信息（Name + Type + Reason）
     * @param graph_name 要展示的Graph名称
     * @param os 输出流（默认cout）
     * @param prefix 每行前缀（格式化用）
     */
    static void showGraphNodeReasons(const std::string& graph_name,
                                     std::ostream& os = std::cout,
                                     const std::string& prefix = "");

    /**
     * @brief 展示所有已处理Graph下「有不能融合原因」的Node信息
     * @param os 输出流（默认cout）
     * @param prefix 每行前缀（格式化用）
     */
    static void showAllGraphNodeReasons(std::ostream& os = std::cout, const std::string& prefix = "");

    /**
     * @brief 获取指定Graph下「有不能融合原因」的Node结构化信息
     * @param graph_name 要查询的Graph名称
     * @return 按Node存储顺序的列表：pair<pair<node_name, node_type>, reason>
     */
    static std::vector<std::pair<std::pair<std::string, std::string>, std::string>> getGraphNodeReasons(const std::string& graph_name);

    // ====================== 辅助接口 ======================
    /**
     * @brief 清空指定Graph的所有数据（处理完一个Graph后可清空，节省内存）
     * @param graph_name 要清空的Graph名称
     */
    static void clearGraphData(const std::string& graph_name);

    /**
     * @brief 清空所有Graph的所有数据
     */
    static void clearAllData();

    /**
     * @brief 获取当前正在处理的Graph名称
     * @return 当前Graph名称（空字符串表示未处理任何Graph）
     */
    static std::string getCurrentGraphName();

private:
    // 单个Node的基础信息（Type + 存储顺序）
    struct NodeInfo {
        std::string node_type;       // 节点类型
        int insert_order;            // 存储顺序（保证按添加顺序展示）
    };

    // 内部存储结构
    struct Storage {
        std::string current_graph_;                                      // 当前正在处理的Graph名称
        std::vector<std::string> graph_process_order_;                   // Graph的处理顺序（按startProcessGraph的调用顺序）
        std::unordered_map<std::string, std::unordered_map<std::string, NodeInfo>> graph_node_info_;  // Graph→Node→(Type + Order)
        std::unordered_map<std::string, std::string> node_fusion_reason_;// Node→不能融合原因（全局）
        int global_node_order_ = 0;                                      // 全局Node插入顺序计数器（保证跨Graph的顺序唯一性）
    };

    /**
     * @brief 获取全局唯一存储实例（线程安全懒加载）
     */
    static Storage& getGlobalStorage();
};

} // namespace ge

#endif  // AUTOFUSE_LOWERING_LOWERING_UTILS_H_
