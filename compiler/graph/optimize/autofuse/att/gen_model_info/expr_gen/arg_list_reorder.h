/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ARG_LIST_REORDER_H_
#define ARG_LIST_REORDER_H_

#include <vector>
#include <unordered_map>
#include <iostream>
#include <queue>
#include <stdexcept>
#include "parser/tuning_space.h"
#include "error_code.h"
#include "base/model_info.h"
#include "axes_priority_reg/axes_priority_reg.h"

namespace att {
// 表征轴优先级的图结构， a->b表示a的优先级高于b
class ArgPriorityGraph {
 public:
  // 构造函数初始化
  explicit ArgPriorityGraph() = default;
  explicit ArgPriorityGraph(size_t n)
      : vertexCount(n),
        adjList(n + 1),  // 顶点编号从1开始
        inDegree(n + 1, 0) {}
  // 检查是否会创建环（模拟添加边后检查）
  bool willCreateCycle(size_t from, size_t to) {
    std::vector<bool> visited(vertexCount + 1, false);
    std::queue<size_t> bfsQueue;

    // 模拟添加边后的状态，从to出发检测是否能回到from
    bfsQueue.push(to);
    while (!bfsQueue.empty()) {
      size_t current = bfsQueue.front();
      bfsQueue.pop();

      for (size_t neighbor : adjList[current]) {
        if (neighbor == from) return true;  // 发现环
        if (!visited[neighbor]) {
          visited[neighbor] = true;
          bfsQueue.push(neighbor);
        }
      }
    }
    return false;
  }

  // 添加有向边
  bool addEdge(size_t from, size_t to) {
    // 参数检查
    if (from == 0u || from > vertexCount || to == 0u || to > vertexCount) {
      GELOGE(FAILED, "node id invalid");
      return false;
    }

    // 检查边是否已存在
    auto &edges = adjList[from];
    if (std::find(edges.begin(), edges.end(), to) != edges.end()) {
      return true;  // 边已存在，直接返回
    }

    // 成环检测
    if (willCreateCycle(from, to)) {
      GELOGI("Create Cycle from %zu to %zu, refuse to add edge", from, to);
      return true;  // 添加会导致环，拒绝操作
    }

    // 执行添加
    edges.push_back(to);
    inDegree[to]++;
    return true;
  }

  // 拓扑排序主入口
  std::vector<size_t> topologicalSort(bool useBFS = true) {
    return useBFS ? kahnAlgorithm() : dfsPostOrder();
  }

 private:
  size_t vertexCount;                      // 顶点总数
  std::vector<std::list<size_t>> adjList;  // 邻接表
  std::vector<size_t> inDegree;            // 顶点入度统计

  // BFS拓扑排序（时间复杂度O(V+E)）
  std::vector<size_t> kahnAlgorithm() {
    std::vector<size_t> result;
    std::queue<size_t> zeroInDegreeQueue;
    auto tempInDegree = inDegree;  // 临时副本避免修改原数据

    // 初始化入度为0的队列
    for (size_t i = 1; i <= vertexCount; ++i) {
      if (tempInDegree[i] == 0) {
        zeroInDegreeQueue.push(i);
      }
    }

    while (!zeroInDegreeQueue.empty()) {
      size_t current = zeroInDegreeQueue.front();
      zeroInDegreeQueue.pop();
      result.push_back(current);

      // 处理邻接顶点
      for (size_t neighbor : adjList[current]) {
        if (--tempInDegree[neighbor] == 0) {
          zeroInDegreeQueue.push(neighbor);
        }
      }
    }

    // 环检测
    if (result.size() != vertexCount) {
      GELOGE(FAILED, "has cycle, failed to toposort");
      return {};
    }
    return result;
  }
  // DFS拓扑排序（时间复杂度O(V+E)）
  std::vector<size_t> dfsPostOrder() {
    std::vector<size_t> result;
    std::vector<bool> visited(vertexCount + 1, false);
    std::vector<bool> recursionStack(vertexCount + 1, false);

    for (size_t i = 1; i <= vertexCount; ++i) {
      if (!visited[i] && hasCycleDFS(i, visited, recursionStack, result)) {
        GELOGE(FAILED, "has cycle, failed to toposort");
        return {};
      }
    }
    std::reverse(result.begin(), result.end());
    return result;
  }

  // DFS递归辅助函数
  bool hasCycleDFS(size_t node, std::vector<bool> &visited, std::vector<bool> &recursionStack,
                   std::vector<size_t> &result) {
    if (recursionStack[node]) {
      return true;  // 发现环
    }
    if (visited[node]) {
      return false;
    }
    visited[node] = true;
    recursionStack[node] = true;

    for (size_t neighbor : adjList[node]) {
      if (hasCycleDFS(neighbor, visited, recursionStack, result)) {
        return true;
      }
    }
    recursionStack[node] = false;
    result.push_back(node);  // 后序位置记录节点
    return false;
  }
};

using ArgPriorityGraphPtr = std::shared_ptr<ArgPriorityGraph>;

class ArgListReorder {
 public:
  explicit ArgListReorder(const TuningSpacePtr &tuning_space) : tuning_space_(tuning_space) {}
  ~ArgListReorder() = default;
  // 排序ArgList入口函数
  Status SortArgList(vector<AttAxisPtr> &arg_list);

 private:
  // 构建ArgList优先级连边图，核心函数
  Status BuildArgListPriorityGraph(const vector<AttAxisPtr> &arg_list);
  Status InitArgListPriorityGraph(const vector<AttAxisPtr> &arg_list);
  bool CheckReduce(const SubAxis *dim, const Expr &repeat, const Expr &stride, const std::vector<TensorPtr> &output_tensors);
  bool CheckBroadcast(const SubAxis *dim, const Expr &repeat, const Expr &stride, const std::vector<TensorPtr> &output_tensors);
  void FindSpecialArgs(const vector<AttAxisPtr> &arg_list);
  Status AddEdgeGroups(const std::vector<std::string> &from_axes, const std::vector<std::string> &to_axes);
  std::map<std::string, size_t> axis_name_2_id_map_;
  std::map<std::string, bool> reduce_map_;
  std::map<std::string, bool> broadcast_map_;
  std::map<std::string, bool> innermost_dim_map_;
  TuningSpacePtr tuning_space_;
  ArgPriorityGraphPtr graph_;
};
}  // namespace att
#endif