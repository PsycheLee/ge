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

#ifndef DTREE_DECISION_TREE_REGRESSOR_H_
#define DTREE_DECISION_TREE_REGRESSOR_H_
#include "log.h"
#include "base_types.h"
#include "error_code.h"
#include "best_numeric_split.h"
#include "mat_data.h"
#include "mse_gain.h"

namespace att {
template <typename T>
struct TypeToString;

template <>
struct TypeToString<int32_t> {
  static constexpr const char *value = "int32_t";
};

template <>
struct TypeToString<uint32_t> {
  static constexpr const char *value = "uint32_t";
};

template <>
struct TypeToString<double> {
  static constexpr const char *value = "double";
};

/**
 * DecisionTreeRegressor 类实现了一个决策树回归模型。
 * 该类提供了训练、预测、序列化等功能。
 */
class DecisionTreeRegressor {
 public:
  typedef BestNumericSplit<MSEGain> NumericSplit;

  DecisionTreeRegressor() = default;

  /**
   * 给决策树设置一个名字，该名字在序列化为cpp代码是作为函数名
   *
   * @param name 决策树的名称
   */
  DecisionTreeRegressor(std::string name) : name_(name){};

  DecisionTreeRegressor(const DecisionTreeRegressor &) = delete;

  DecisionTreeRegressor &operator=(const DecisionTreeRegressor &) = delete;

  virtual ~DecisionTreeRegressor() {
    for (size_t i = 0U; i < children_.size(); ++i) {
      if (children_[i] != nullptr) {
        delete children_[i];
        children_[i] = nullptr;
      }
    }
    children_.clear();
  }

  /**
   * 训练决策树模型
   *
   * @param data 训练数据
   * @param labels 标签数据
   * @param mini_leaf_num 最小叶子节点数，值越小精度越高，同时可能导致过拟合
   * @param mini_gain_split 最小增益分割，值太小可能导致过拟合
   * @param max_depth 最大深度
   * @return 训练后的最佳增益
   */
  template <typename T>
  double Train(MatData<T> data, MatData<T> labels, const size_t mini_leaf_num = 1U,
               const double mini_gain_split = 1e-6, const size_t max_depth = 20U) {
    if (data.GetRows() != labels.GetRows()) {
      ATTLOGE(PARAM_INVALID, "Invalid input size data[%zu] and labels[%zu].", data.GetRows(), labels.GetRows());
      return 0.0;
    }

    if (mini_leaf_num == 0U) {
      ATTLOGE(PARAM_INVALID, "mini leaf num must greater than 0.");
      return 0.0;
    }

    if (max_depth == 0U) {
      ATTLOGE(PARAM_INVALID, "max depth must greater than 0.");
      return 0.0;
    }

    MSEGain gain_function;
    return Train(data, 0U, data.GetRows(), labels, mini_leaf_num, mini_gain_split, max_depth, gain_function);
  }

  /**
   * 预测单个数据点的值
   *
   * @param point 输入数据点
   * @return 预测值
   */
  template <typename T>
  T Predict(const std::vector<T> &point) const {
    if (children_.size() != kChildNum) {
      return prediction_;
    }

    auto direction = CalculateChoiceDirection(point);
    if (direction == SIZE_MAX) {
      return prediction_;
    }
    return (double)children_[direction]->Predict(point);
  }

  /**
   * 预测多个数据点的值
   *
   * @param data 输入数据矩阵
   * @param predictions 预测结果向量
   */
  template <typename T>
  void Predict(MatData<T> &data, std::vector<T> &predictions) {
    if (children_.size() == 0U) {
      predictions.resize(data.GetRows(), prediction_);
      return;
    }

    predictions.resize(data.GetRows());
    for (size_t i = 0U; i < data.GetRows(); ++i) {
      std::vector<T> row;
      if (data.Row(i, row) != SUCCESS) {
        return;
      }
      predictions[i] = (double)Predict(row);
    }
  }

  /**
   * 获取子树的数量
   *
   * @return 子树的数量
   */
  size_t ChildrenNum() const {
    return children_.size();
  }

  /**
   * 获取叶子节点的数量
   *
   * @return 叶子节点的数量
   */
  size_t LeavesNum() const {
    if (this->ChildrenNum() == 0U) {
      return 1U;
    }

    size_t num_leaves = 0U;
    for (size_t i = 0U; i < this->ChildrenNum(); ++i) {
      num_leaves += children_[i]->LeavesNum();
    }

    return num_leaves;
  }

  /**
   * 获取分割特征的索引
   *
   * @return 分割特征的索引
   */
  size_t SplitFeature() const {
    return split_feature_;
  }

  /**
   * 获取预测值
   *
   * @return 预测值
   */
  double Prediction() const {
    return prediction_;
  }

  /**
   * 获取分割信息
   *
   * @return 分割信息向量
   */
  std::vector<double> &SplitInfo() {
    return split_info_;
  }

  /**
   * 获取决策树的名称
   *
   * @return 决策树的名称
   */
  std::string GetName() const {
    return name_;
  }

  const DecisionTreeRegressor &Child(const size_t index) const {
    if (index >= children_.size()) {
      ATTLOGE(PARAM_INVALID, "Invalid child index = %zu.", index);
      throw std::invalid_argument("error input, index: " + std::to_string(index));
      return *this;
    }
    return *children_[index];
  }

  DecisionTreeRegressor &Child(const size_t index) {
    if (index >= children_.size()) {
      ATTLOGE(PARAM_INVALID, "Invalid child index = %zu.", index);
      throw std::invalid_argument("error input, index: " + std::to_string(index));
      return *this;
    }
    return *children_[index];
  }

  /**
   * 序列化决策树为cpp可以执行代码
   *
   * @param node 决策树节点
   * @param features 特征名称向量
   * @param tabs 缩进级别
   * @return 序列化后的字符串
   */
  static std::string Serialize(DecisionTreeRegressor &node, std::vector<std::string> &features, uint32_t tabs = 1U) {
    std::string code;
    if ((node.ChildrenNum() == kChildNum) && (node.SplitInfo().size() > 0U)) {
      code += GetTabStr(tabs) + "if (feature_vector[" + std::to_string(node.SplitFeature()) +
              "] <= " + std::to_string(node.SplitInfo()[0]) + ") {\n";
      tabs++;
      code += Serialize(node.Child(0U), features, tabs);
      tabs--;
      code += GetTabStr(tabs) + "}\n" + GetTabStr(tabs) + "else {\n";
      tabs++;
      code += Serialize(node.Child(1U), features, tabs);
      tabs--;
      code += GetTabStr(tabs) + "}\n";
    } else {
      code += GetTabStr(tabs) + "return " + std::to_string(node.Prediction()) + ";\n";
    }
    return code;
  }

  /**
   * 将决策树序列化到文件
   *
   * @param node 决策树节点
   * @param features 特征名称向量
   * @param file 输出文件路径
   * @return 序列化状态
   */
  template <typename T>
  static Status SerializeToFile(DecisionTreeRegressor &node, std::vector<std::string> &features,
                                const std::string &file) {
    std::ofstream out_file(file);
    if (out_file.is_open()) {
      std::string code = Serialize(node, features);
      std::stringstream output;
      std::string func_name;
      if (node.GetName() == "") {
        func_name = "DtreePredict";
      } else {
        func_name = node.GetName();
      }
      output << "static inline " << TypeToString<T>::value << " " << func_name << "(const std::vector<"
             << TypeToString<T>::value << "> &feature_vector) {\n";
      output << code;
      output << "}";
      out_file << output.str();
      out_file.close();
      return SUCCESS;
    } else {
      ATTLOGE(FAILED, "open file = %s faied.", file.c_str());
      return FAILED;
    }
  }

 private:
  /**
   * 计算切分方向
   *
   * @param point 输入数据点
   * @return 切分方向
   */
  template <typename T>
  inline size_t CalculateChoiceDirection(const std::vector<T> &point) const {
    return NumericSplit::CalculateDirection(point[split_feature_], split_info_);
  }

  /**
   * 生成指定数量的缩进字符串
   *
   * @param num 缩进级别
   * @return 缩进字符串
   */
  static inline std::string GetTabStr(uint32_t num) {
    std::string tabs;
    for (uint32_t i = 0U; i < num; i++) {
      tabs += '\t';
    }
    return tabs;
  }

  /**
   * 训练决策树模型（内部实现）
   *
   * @param data 训练数据
   * @param begin 数据起始索引
   * @param count 数据数量
   * @param labels 标签数据
   * @param mini_leaf_num 最小叶子节点数
   * @param mini_gain_split 最小增益分割
   * @param max_depth 最大深度
   * @param gain_function 增益函数
   * @return 训练后的最佳增益
   */
  template <typename T>
  double Train(MatData<T> &data, const size_t begin, const size_t count, MatData<T> &labels, const size_t mini_leaf_num,
               const double mini_gain_split, const size_t max_depth, MSEGain &gain_function) {
    // 保证一个模型可以用新数据重新训练
    for (size_t i = 0U; i < children_.size(); ++i) {
      if (children_[i] != nullptr) {
        delete children_[i];
        children_[i] = nullptr;
      }
    }
    children_.clear();

    double best_gain = 0.0;
    {
      std::vector<T> cols;
      MatData<T> rows;
      if (labels.Rows(begin, begin + count - 1U, rows) != SUCCESS) {
        return 0.0;
      }
      if (rows.Col(0U, cols) != SUCCESS) {
        return 0.0;
      }
      best_gain = gain_function.Evaluate(cols);
    }
    size_t best_feature = data.GetCols();

    if (max_depth != 1U) {
      // 遍历每个特性，找出最优的特征切分
      for (size_t i = 0U; i < data.GetCols(); i++) {
        double feature_gain = -DBL_MAX;
        std::vector<T> split_data;
        MatData<T> rows;
        if (data.Rows(begin, begin + count - 1U, rows) != SUCCESS) {
          break;
        }
        if (rows.Col(i, split_data) != SUCCESS) {
          break;
        }
        if (labels.Rows(begin, begin + count - 1U, rows) != SUCCESS) {
          break;
        }
        // 计算某个特征最小均方差
        feature_gain = NumericSplit::SplitIfBetter(best_gain, split_data, rows, mini_leaf_num,
                                                   mini_gain_split, split_info_, gain_function);
        if (feature_gain == DBL_MAX) {
          continue;
        }

        best_feature = i;
        best_gain = feature_gain;
        // 最好收益无需继续查询
        if (best_gain >= 0.0) {
          break;
        }
      }
    }
    // 找到最优切分特征
    if (best_feature != data.GetCols()) {
      split_feature_ = best_feature;
      size_t num_children = 0U;
      num_children = NumericSplit::ChildrenNum(split_info_);

      // 根据split信息切出左右树
      std::unique_ptr<std::vector<size_t>> child_recorded = std::make_unique<std::vector<size_t>>(count);
      if (child_recorded == nullptr) {
        ATTLOGE(FAILED, "alloc mem failed.");
        return 0.0;
      }
      for (size_t j = begin; j < begin + count; ++j) {
        child_recorded->at(j - begin) = NumericSplit::CalculateDirection(data(j, best_feature), split_info_);
      }
      // 计算左右树的节点个数
      std::unique_ptr<std::vector<size_t>> child_counts = std::make_unique<std::vector<size_t>>(num_children);
      if (child_counts == nullptr) {
        ATTLOGE(FAILED, "alloc mem failed.");
        return 0.0;
      }
      for (size_t i = begin; i < begin + count; ++i) {
        child_counts->at(child_recorded->at(i - begin))++;
      }

      // best_gain这个逻辑可以用来做内部定位
      best_gain = 0.0;
      size_t cur_col = begin;

      // 把数据集根据左右树分割开来，通过swap交换数据
      for (size_t i = 0U; i < num_children; ++i) {
        size_t cur_child_begin = cur_col;
        for (size_t j = cur_child_begin; j < begin + count; ++j) {
          if (child_recorded->at(j - begin) == i) {
            std::swap(child_recorded->at(cur_col - begin), child_recorded->at(j - begin));
            data.SwapRows(cur_col, j);
            labels.SwapRows(cur_col, j);
            ++cur_col;
          }
        }

        DecisionTreeRegressor *child = new (std::nothrow) DecisionTreeRegressor();
        if (child == nullptr) {
          ATTLOGE(MEM_ALLOC_FAILED, "decision tree alloc failed.");
          return 0.0;
        }
        // 对子树递归训练
        double childGain = child->Train(data, cur_child_begin, cur_col - cur_child_begin, labels, mini_leaf_num,
                                        mini_gain_split, max_depth - 1U, gain_function);
        best_gain += double(child_counts->at(i)) / double(count) * (-childGain);
        children_.push_back(child);
      }
    } else {
      // 不需要切分直接返回平均值
      std::vector<T> col_data;
      MatData<T> rows;
      if (labels.Rows(begin, begin + count - 1U, rows) != SUCCESS) {
        return 0.0;
      }
      if (rows.Col(0U, col_data) != SUCCESS) {
        return 0.0;
      }
      prediction_ = gain_function.OutputLeafValue(col_data);
    }
    ATTLOGD("Current train tree best gain = %f, max_depth = %zu.", best_gain, max_depth);
    return -best_gain;
  }

 private:
  std::vector<DecisionTreeRegressor *> children_;  // 子树向量
  double prediction_;                              // 预测值
  size_t split_feature_;                           // 分割特征的索引
  std::vector<double> split_info_;                 // 分割信息, 叶子节点没有分割信息
  std::string name_;                               // 决策树的名称
};
}  // namespace att
#endif