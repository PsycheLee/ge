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

#ifndef PARSER_TUNING_SPACE_H_
#define PARSER_TUNING_SPACE_H_

#include <vector>
#include <string>
#include <memory>
#include <iostream>
#include <sstream>
#include "ascend_ir.h"
#include "graph/node.h"
#include "base_types.h"
#include "base_expr.h"
#include "model_info.h"

namespace att {
constexpr int32_t kVarValue = -1;
constexpr int64_t kDefaultSizeValue = -1;
constexpr int32_t kInvalidIndex = -1;
const std::string kNodeData = "Data";
const std::string kNodeWorkspace = "Workspace";
const std::string kNodeOutput = "Output";
const std::string kNodeTbufData = "TbufData";
const std::string kNodeLoad = "Load";

const std::unordered_map<AxisPosition, std::string> AxisType2Str = {
  {AxisPosition::OUTER, "OUTER"},
  {AxisPosition::INNER, "INNER"},
  {AxisPosition::ORIGIN, "ORIGIN"},
  {AxisPosition::MERGED, "MERGED"},
  {AxisPosition::POSERR, "INVALID"},
};

const std::unordered_map<HardwareDef, std::string> HardwareType2Str = {
  {HardwareDef::GM, "GM"},
  {HardwareDef::L1, "L1"},
  {HardwareDef::L2, "L2"},
  {HardwareDef::L0A, "L0A"},
  {HardwareDef::L0B, "L0B"},
  {HardwareDef::L0C, "L0C"},
  {HardwareDef::UB, "UB"},
  {HardwareDef::BTBUF, "BTBUF"},
  {HardwareDef::CORENUM, "CORENUM"},
  {HardwareDef::HARDWAREERR, "INVALID"},
};

const std::unordered_map<PipeType, std::string> PipeType2Str = {
  {PipeType::AIC_MTE1, "AIC_MTE1"},
  {PipeType::AIC_MTE2, "AIC_MTE2"},
  {PipeType::AIC_FIXPIPE, "AIC_FIXPIPE"},
  {PipeType::AIC_MAC, "AIC_MAC"},
  {PipeType::AIV_MTE2, "AIV_MTE2"},
  {PipeType::AIV_MTE3, "AIV_MTE3"},
  {PipeType::AIV_VEC, "AIV_VEC"},
  {PipeType::AICORE_MTE1, "AICORE_MTE1"},
  {PipeType::AICORE_MTE2, "AICORE_MTE2"},
  {PipeType::AICORE_MTE3, "AICORE_MTE3"},
  {PipeType::AICORE_CUBE, "AICORE_CUBE"},
  {PipeType::AICORE_VEC, "AICORE_VEC"},
  {PipeType::PIPE_NONE, "INVALID"},
};

struct SizeInfo {
  Expr GetSize() const
  {
    if (size_expr_ != nullptr) {
      return size_expr_;
    }
    if (value > kDefaultSizeValue) {
      return IntImm(value);
    }
    if (is_zero) {
      Expr size = IntImm(0);
      return size;
    }
    Expr size = IntImm(1U);
    Expr cur_size;
    if (nums.size() == 0U) {
      size = IntImm(1U);
    } else {
      for (auto &num : nums) {
        cur_size = Var(num);
        size = Mul(size, cur_size);
      }
    }
    for (auto &den : dens) {
      cur_size = Var(den);
      size = Div(size, cur_size);
    }
    return size;
  }
  Expr size_expr_{nullptr};

  int64_t value = kDefaultSizeValue;
  bool is_zero = false;
  std::vector<std::string> nums;
  std::vector<std::string> dens;
  bool IsContain(const SizeInfo &size) {
    std::set<std::string> nums_set(nums.begin(), nums.end());
    std::set<std::string> dens_set(dens.begin(), dens.end());
    for (auto &num : size.nums) {
      if (nums_set.find(num) == nums_set.end()) {
        return false;
      }
    }
    for (auto &den : size.dens) {
      if (dens_set.find(den) == dens_set.end()) {
        return false;
      }
    }
    return true;
  }
  SizeInfo Subs(const SizeInfo &size) {
    if (!IsContain(size)) {
      return *this;
    }
    std::set<std::string> input_nums_set(size.nums.begin(), size.nums.end());
    std::set<std::string> input_dens_set(size.dens.begin(), size.dens.end());
    SizeInfo subs_info;
    for (auto &num : this->nums) {
      if (input_nums_set.find(num) == input_nums_set.end()) {
        subs_info.nums.push_back(num);
      }
    }
    for (auto &den : this->dens) {
      if (input_dens_set.find(den) == input_dens_set.end()) {
        subs_info.dens.push_back(den);
      }
    }
    return subs_info;
  }
  std::pair<int64_t, int64_t> value_range = {-1, -1};
};

struct SparseInfo {
  int64_t sparse_type = -1;
  int64_t group_id = -1;
  int64_t sparse_idx = 0;
  std::string token;
};

struct SparseArg {
  std::string name;
  SparseInfo sparse_group;
  std::string basic;
};

struct SubAxis;
using SubAxisPtr = std::shared_ptr<SubAxis>;

struct SubAxis {
  std::string ToString() const
  {
    std::stringstream ss;
    ss << "name: " << name
       << ", is_bind_multi_core: " << is_bind_multi_core
       << ", is_split: " << is_split
       << ", is_last: " << is_last
       << ", enable_pad: " << enable_pad
       << ", is_node_innerest_dim: " << is_node_innerest_dim
       << ", align: " << align
       << ", axis_type: " << AxisType2Str.at(axis_type);
    ss << ", repeat: " << ((GetRepeat() != nullptr) ? GetRepeat()->Str() : "");
    ss << ", orig_axis_name: ";
    for (auto &name : orig_axis_name) {
      ss << name << ",";
    }
    ss << ", parent_axis_name: ";
    for (auto &axis : parent_axis) {
      ss << axis->name << ",";
    }
    return ss.str();
  }

  Expr GetRepeat() const
  {
    return repeat.GetSize();
  }

  // 轴基本信息
  std::string name;
  AxisPosition axis_type; // 轴类型
  bool is_bind_multi_core = false; // 该轴是否block切分，是否要技术block inner
  bool enable_tail = false; // 是否能做不对齐tail
  bool is_split = false; // outer轴允许split，目前未被使用
  bool enable_pad = false; // 是否允许对轴做pad
  bool is_last = false; // 原始轴的最内切分轴，用于设定轴的默认初始值
  bool is_node_innerest_dim = false; // 是否是某个node的最内轴，用于决定轴的搜索优先级
  uint32_t align = 1U; // 轴对齐要求
  SizeInfo repeat; // 轴大小
  int32_t value = kVarValue; // 添加一个value字段，如果该轴shape是常量，设置该值，-1表示变量

  //轴关联信息
  std::vector<std::string> orig_axis_name; // 原始轴信息
  // 上面两个信息是否和下面的有重复定义
  std::vector<SubAxisPtr> orig_axis;
  std::vector<SubAxisPtr> parent_axis;

  // sparse信息
  SparseInfo sparse_group; // 记录axis是否属于属于哪几个sparsegroup
  std::string basic;
  std::map<uint32_t, std::vector<int64_t>> axis_continuous_map; // key:对应输入的索引，value：dim索引范围
};

struct Tensor {
  std::string ToString()
  {
    std::stringstream ss;
    ss << "name: " << name
       << ", datasize: " << data_type_size
       << ", resource_id: " << resource_id;
    ss << "axis {";
    for (auto &axis : dim_info) {
      ss << axis->name << ", ";
    }
    ss << "}, ";
    return ss.str() + GetRepeat() + GetStride();
  }

  std::string GetStride() const
  {
    std::stringstream ss;
    ss << ", stride: {";
    for (auto &tensor_size : stride) {
      std::string size = (tensor_size.GetSize() != nullptr) ? tensor_size.GetSize()->Str() : "";
      ss << size << ", ";
    }
    ss << "}";
    ss << ", ori_stride: {";
    for (auto &tensor_size : ori_stride) {
      std::string size = (tensor_size.GetSize() != nullptr) ? tensor_size.GetSize()->Str() : "";
      ss << size << ", ";
    }
    ss << "}";
    return ss.str();
  }

  std::string GetRepeat() const
  {
    std::stringstream ss;
    ss << ", repeat: {";
    for (auto &tensor_size : repeat) {
      std::string size = (tensor_size.GetSize() != nullptr) ? tensor_size.GetSize()->Str() : "";
      ss << size << ", ";
    }
    ss << "}";
    ss << ", ori_repeat: {";
    for (auto &tensor_size : ori_repeat) {
      std::string size = (tensor_size.GetSize() != nullptr) ? tensor_size.GetSize()->Str() : "";
      ss << size << ", ";
    }
    ss << "}";
    return ss.str();
  }

  std::string name; // tensor name = node_name + "_output_" + out_id;
  uint32_t data_type_size; // 数据类型的大小
  int32_t resource_id = -1; // 来源于哪一个container,对应container的containerId
  std::string owner_node; // 所属的node_name
  std::string node_type; // 就是对应node的type
  std::string data_type; // 数据类型
  std::vector<SubAxisPtr> dim_info; // 向量轴信息
  std::vector<SizeInfo> repeat; // tensor向量轴的repeat
  std::vector<SizeInfo> stride; // tensor向量轴的stride
  std::vector<SubAxisPtr> ori_dim_info; // tensor 非向量轴且是block inner的轴
  std::vector<SizeInfo> ori_repeat; // ori_dim_info repeat
  std::vector<SizeInfo> ori_stride; // ori_dim_info stride, stride可能是0
  std::vector<int32_t> orig_idx; // 向量轴对应原始轴index（位置信息）
  std::vector<bool> loop_info; // 记录向量轴哪些在loop里面
  HardwareDef loc = HardwareDef::GM; // tensor 物理位置
};
using TensorPtr = std::shared_ptr<Tensor>;

struct NodeInfo {
  std::string name; // ascendc api name, 也是图node name
  std::string node_type; // Data、Store、Workspace、api,根据此type可以从已注册的api接口中获取内部buffer以及api的性能公式
  std::string trans_config; // 预留
  std::vector<TensorPtr> inputs; // node 输入tensor
  std::vector<TensorPtr> outputs; // node 输出tensor
  std::vector<SubAxisPtr> loop_axes; // node loop size
  std::vector<SubAxisPtr> in_loop_axes; // 节点指令发射涉及的范围
  uint32_t depth = 1U; // node 输出tensor mem队列深度最大值
};

struct Container {
  explicit Container(const std::string &name) : name(name) {}
  std::vector<std::vector<TensorPtr>> GetCoTensors()
  {
    return coexist_tensors;
  }
  virtual int32_t GetBufferNum() const = 0;
  std::string name;
  int32_t container_id;
  Expr align;
  std::vector<TensorPtr> allocated_tensors; // queue或者buf分配了哪些tensor
  std::vector<HardwareDef> buf_location; // queue或者buf涉及哪些硬件
  std::vector<std::vector<TensorPtr>> coexist_tensors;  // coexist_tensors表示tensor共存且位于同一scope,比如tbuf做pingpong、tqueue中两个tensor同时存在
};
using ContainerPtr = std::shared_ptr<Container>;

struct Queue : public Container {
  explicit Queue(const std::string &name) : Container(name) {}
  int32_t GetBufferNum() const
  {
    return buffer_num;
  }
  int32_t buffer_num = 1;
};

struct Buf : public Container {
  explicit Buf(const std::string &name) : Container(name) {}
  int32_t GetBufferNum() const
  {
    return buffer_num;
  }
  int32_t buffer_num = 1;
};

struct TuningSpace {
  std::vector<ContainerPtr> containers; // queue和buf所有信息
  std::vector<SubAxisPtr> sub_axes; // 所有轴信息
  std::vector<NodeInfo> node_infos; // 所有ascir api信息
  std::vector<std::vector<SubAxisPtr>> block_dims; // block outer轴大小
  std::map<SubAxisPtr, std::set<HardwareDef>> related_scopes; // 向量轴涉及多少mem 类型
  GraphInputInfo graph_input_infos; // graph输入信息
};
using TuningSpacePtr = std::shared_ptr<TuningSpace>;
} // namespace att

#endif // PARSER_TUNING_SPACE_H_