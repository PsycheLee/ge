/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_NODE_MATCHER_H
#define CANN_GRAPH_ENGINE_NODE_MATCHER_H

#include "graph/node.h"
#include "framework/common/types.h"
#include "common/util/mem_utils.h"
#include "common/checker.h"
#include "graph/utils/constant_utils.h"
namespace ge {
namespace fusion {
class NodeMatcher {
 public:
  /**
   * 返回t_node是否与p_node匹配
   * @param p_node 匹配图pattern graph中的node
   * @param t_node 待匹配图target graph中的node
   * @return
   */
  virtual bool IsMatch(const NodePtr &p_node, const NodePtr &t_node) const = 0;
  virtual ~NodeMatcher() = default;
};

class DataMatcher : public NodeMatcher {
 public:
  bool IsMatch(const NodePtr &p_node, const NodePtr &t_node) const override {
    (void)p_node;
    (void)t_node;
    return true;
  };
};

class ConstantWithValueMatcher : public NodeMatcher {
 public:
  bool IsMatch(const NodePtr &p_node, const NodePtr &t_node) const override;
};

class ConstantMatcher : public NodeMatcher {
 public:
  bool IsMatch(const NodePtr &p_node, const NodePtr &t_node) const override;
};

class NormalNodeMatcher : public NodeMatcher {
 public:
  bool IsMatch(const NodePtr &p_node, const NodePtr &t_node) const override;
};

static inline std::shared_ptr<NodeMatcher> GetOrCreateNodeMatcher(const NodePtr &node) {
  if (strcmp(node->GetTypePtr(), DATA) == 0) {
    static std::shared_ptr<NodeMatcher> data_matcher = MakeShared<DataMatcher>();
    GE_ASSERT_NOTNULL(data_matcher);
    return data_matcher;
  } else if (ConstantUtils::IsRealConst(node->GetOpDesc())) {
    static std::shared_ptr<NodeMatcher> const_matcher = MakeShared<ConstantMatcher>();
    GE_ASSERT_NOTNULL(const_matcher);
    return const_matcher;
  } else {
    static std::shared_ptr<NodeMatcher> normal_matcher = MakeShared<NormalNodeMatcher>();
    GE_ASSERT_NOTNULL(normal_matcher);
    return normal_matcher;
  }
}

inline bool IsNodeMatchWith(const NodePtr &p_node, const NodePtr &t_node) {
  return GetOrCreateNodeMatcher(p_node)->IsMatch(p_node, t_node);
}
} // namespace fusion
} // namespace ge
#endif  // CANN_GRAPH_ENGINE_NODE_MATCHER_H
