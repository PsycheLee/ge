/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef GE_GRAPH_FUSION_MATCH_RESULT_H
#define GE_GRAPH_FUSION_MATCH_RESULT_H

#include "inc/external/ge/fusion/pattern.h"
#include "ge_common/ge_api_types.h"
#include "graph/node.h"

namespace ge {
namespace fusion {
/**
 * node输出tensor锚点，锚点标记了节点的第几个输出tensor
 */
struct TensorAnchorDesc {
  NodePtr node;
  int32_t output_idx;
};

class MatchResultImpl;
class MatchResult {
 public:
  /**
   * 定义匹配结果，入参为pattern即匹配定义。
   * 在match result中，target node为根据pattern node匹配到的节点，与pattern node是一一对应的
   * @param pattern
   */
  MatchResult(const Pattern *const pattern);
  MatchResult(const MatchResult &other);
  MatchResult(MatchResult &&other) noexcept ;
  MatchResult &operator=(const MatchResult &other);
  MatchResult &operator=(MatchResult &&other) noexcept ;

  /**
   * 判断pattern中node是否已找到匹配
   * todo 该接口作为匹配中间状态的判断，不适合放在match result中，下次挪出来
   * @param pattern_node
   * @return
   */
  bool HasPatternNodeMatched(const NodePtr &pattern_node) const;

  /**
   * 根据pattern node获取到匹配到的target node
   * @param pattern_node
   * @return
   */
  NodePtr GetTargetNode(const NodePtr &pattern_node) const;

  /**
   * 获取所有匹配到的节点。
   * @param pattern_node
   * @return
   */
  std::vector<NodePtr> GetTargetNodes() const;

  /**
   * 增加一个tensor锚点匹配对
   * @param pattern_node_out_tensor
   * @param target_node_out_tensor
   * @return
   */
  Status AppendNodeMatchPair(const TensorAnchorDesc &pattern_node_out_tensor,
                             const TensorAnchorDesc &target_node_out_tensor);

  /**
   * 为输出索引为pattern_output_idx的pattern输出，增加tensor锚点匹配对
   * @param pattern_node_out_tensor
   * @param target_node_out_tensor
   * @param pattern_output_idx
   * @return
   */
  Status AppendPatternOutputMatchPair(const TensorAnchorDesc &pattern_node_out_tensor,
                                      const TensorAnchorDesc &target_node_out_tensor, int32_t pattern_output_idx);

  /**
   * 获取索引为idx的pattern输入，对应的目标tensor锚点
   * @return
   */
  std::map<int32_t, TensorAnchorDesc> GetInputIdx2TargetTensorAnchor() const;

  /**
   * 获取索引为idx的pattern输出，对应的目标tensor锚点
   * @return
   */
  std::map<int32_t, TensorAnchorDesc> GetOutputIdx2TargetTensorAnchor() const;

  /**
   * 将match result序列化为字符串
   */
  std::string ToString() const;

  ~MatchResult();

 private:
  std::unique_ptr<MatchResultImpl> impl_;
};
}  // namespace fusion
}  // namespace ge
#endif  // GE_GRAPH_FUSION_MATCH_RESULT_H
