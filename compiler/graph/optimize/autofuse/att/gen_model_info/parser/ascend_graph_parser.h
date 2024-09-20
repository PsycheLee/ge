/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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

#ifndef PARSER_ASCEND_GRAPH_PARSER_H_
#define PARSER_ASCEND_GRAPH_PARSER_H_

#include "tuning_space.h"
#include "graph/compute_graph.h"
#include "error_code.h"

namespace att {
struct ScheduleAttr {
  std::vector<ascir::Axis> sched_axis_info; // sched axis info
  std::vector<int64_t> block_out_dim_info; // block outer axis ids
  int64_t exe_order;
  int64_t loop_axis_id;
  std::vector<int64_t> valid_axes_ids;  // node vectorized axes ids
};

class AscendGraphParser {
public:
  explicit AscendGraphParser(TuningSpacePtr tuning_space) : tuning_space_(tuning_space) {}
  virtual ~AscendGraphParser() = default;

  Status GraphParser(const ascir::Graph &graph);

private:
  // 获取所有轴对应的原始轴id
  void ParserOriginAxis(const ascir::Graph &graph);

  // 根据图中node解析调度信息
  void ParserSchedInfo(const ascir::Graph &graph);

  // 创建求解器需要的轴信息
  Status CreateSubAxisInfo(const ascir::Graph &graph);

  // 把ascir 轴转换为 att轴信息
  void ParserSubAxis(const ascir::Axis &axis, const ascir::Graph &graph, SubAxisPtr &sub_axis_ptr);

  // 构建轴之间的关系，轴的父轴和原始轴
  void MakeSubAxisRelation(void);

  // 解析tensor内存信息
  Status ParseTensorMemInfo(const ascir::TensorAttr &ascir_tensor_info, const TensorPtr &tensor);

  void ComputeTensorOrigIdx(TensorPtr &tensor);

  // 计算tensor大小
  void ComputeTensorSizes(TensorPtr &tensor, ascir::TensorView &tensor_view, const ascir::Graph &graph,
                          const std::vector<int64_t> &loop_inside_axis);

  // 获取tensor的大小
  Status GetTensorSizes(TensorPtr &tensor, ascir::TensorView &tensor_view, const ascir::Graph &graph,
                        int64_t &loop_axis, const std::vector<int64_t> &loop_inside_axis_ids);

  // 获取tensor属性信息
  Status GetTensorAttrs(const ge::NodePtr &node, const TensorPtr &tensor,
    size_t id, bool input);

  // 设置遍历轴优先级和默认值
  void SetAxisPriority(const ascir::Graph &graph);

  // 解析node output tensors
  Status ParserNodeOutputInfos(const ge::NodePtr &ge_node, const ascir::Graph &graph,
                               int64_t &loop_axis, NodeInfo &node_info,
                               const std::vector<int64_t> &loop_inside_axis);

  void UpdateTensorLocType(const ge::NodePtr &ge_node, size_t &in_id, TensorPtr &tensor);

  // 解析node input tensors
  Status ParserNodeInputInfos(const ge::NodePtr &ge_node, const ascir::Graph &graph,
                              int64_t &loop_axis, NodeInfo &node_info,
                              const std::vector<int64_t> &loop_inside_axis);
  // 解析block outer信息
  void ParserBlockDimInfo(const ascir::Graph &graph);

  // 转换ascendir的size，后续统一无需转换
  SizeInfo ConvertAscirSize(const ascir::SizeExpr &tensor_size, const ascir::Graph &graph);

  // 更新共存tensor信息，设置tensor对应的container
  void UpdateContainer(ContainerPtr &container, const int32_t new_id);

  // 转换node信息到tuning space
  Status ConvertNodeInfos(const ge::NodePtr &node, const ScheduleAttr &attrs, const ascir::Graph &graph);

  // 把graph信息解析为tuning space
  Status ConvertToTuningSpace(const ascir::Graph &graph);

  // 更新tensor信息到tuning space
  void AssembleTensorInfos();

  // sparse场景
  void GetAxisInfoForSparse();

  void FIndOrigAxisFirstVecAxis(std::vector<int64_t> vec);

  Status ParserSparseInfos(const ascir::Graph &graph);

  // 解析ascir graph可选属性信息
  void ParserOptionalInfos(const ascir::Graph &graph);

  // 打印tuning space信息
  std::string TuningSpacePrint(const SubAxis &sub_axis);

  std::string TuningSpacePrint(const Tensor &tensor);

  std::string TuningSpacePrint(const Container &container);

  std::string TuningSpacePrint(const NodeInfo &node_info);

  std::string TuningSpacePrint();

private:
  std::map<std::string, TensorPtr> tensor_info_; // 记录所有tensor信息，目前未用到
  std::map<size_t, SubAxisPtr> sub_axes_info_; // 轴id到att处理过的轴信息
  std::map<size_t, ge::NodePtr> exc_order_node_; // <执行序，执行node>
  std::map<int64_t, ascir::Axis> axes_info_; // 记录图上的所有轴信息
  std::map<int32_t, ContainerPtr> queue_containers_; // 图上的queue信息
  std::map<int32_t, ContainerPtr> buf_containers_; // 图上的buf信息
  std::unordered_map<int64_t, std::vector<int64_t>> orig_axes_info_; // 获取所有轴对应的原始轴id
  std::unordered_map<int64_t, std::vector<int64_t>> parent_axes_info_; // 获取所有轴对应父轴id
  std::unordered_map<int64_t, int64_t> orig_to_first_vec_id_; // 一个原始轴出现在第一个vectorized轴id（稀疏场景）
  std::map<ContainerPtr, std::map<int32_t, std::vector<TensorPtr>>> combined_tensors_; // 一个container里面的tensor是否共存
  std::map<ge::NodePtr, ScheduleAttr> graph_sched_info_; // node的调度信息
  TuningSpacePtr tuning_space_;
};
} // namespace att

#endif // PARSER_ASCEND_GRAPH_PARSER_H_