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

#ifndef DTREE_MAT_DATA_H_
#define DTREE_MAT_DATA_H_
#include <climits>
#include "common/checker.h"
#include "base/base_types.h"

namespace att {
// 矩阵数据类，提供了矩阵的基本操作，包括构造、析构、拷贝、移动、赋值
// 提供了矩阵元素的访问、行和列的交换、子矩阵的获取等功能
template <typename T>
class MatData {
 public:
  MatData(size_t r, size_t c) : rows_(r), cols_(c) {
    data_ = new (std::nothrow) T *[rows_];
    if (data_ == nullptr) {
      GELOGE(ge::MEMALLOC_FAILED, "data alloc failed.");
      throw std::invalid_argument("alloc failed.");
      return;
    }
    real_data_ = new (std::nothrow) T[rows_ * cols_];
    if (real_data_ == nullptr) {
      delete[] data_;
      data_ = nullptr;
      GELOGE(ge::MEMALLOC_FAILED, "real_data_ alloc failed.");
      throw std::invalid_argument("alloc failed.");
      return;
    }
    for (size_t i = 0U; i < rows_; ++i) {
      data_[i] = &real_data_[i * cols_];
    }
    // 初始化矩阵元素为0
    for (size_t i = 0U; i < rows_; ++i) {
      for (size_t j = 0U; j < cols_; ++j) {
        data_[i][j] = T();
      }
    }
  }

  MatData() = default;

  // 拷贝构造函数（深拷贝）
  MatData(const MatData &other) {
    MatDataDepthCopy(other);
  }

  MatData(MatData &&other) noexcept
      : data_(other.data_), rows_(other.rows_), cols_(other.cols_), real_data_(other.real_data_) {
    other.data_ = nullptr;
    other.rows_ = 0U;
    other.cols_ = 0U;
    other.real_data_ = nullptr;
  }

  virtual ~MatData() {
    // real_data为空表示数据被转移
    if (real_data_ == nullptr) {
      return;
    }
    FreeData();
  }

  // 赋值运算符（深拷贝）
  MatData &operator=(const MatData &other) {
    if (this == &other) {
      return *this;
    }
    MatDataDepthCopy(other);
    return *this;
  }

  MatData &operator=(MatData &&other) noexcept {
    if (this == &other) {
      return *this;
    }
    data_ = other.data_;
    rows_ = other.rows_;
    cols_ = other.cols_;
    real_data_ = other.real_data_;
    other.data_ = nullptr;
    other.rows_ = 0U;
    other.cols_ = 0U;
    other.real_data_ = nullptr;
    return *this;
  }

  T &operator()(size_t row, size_t col) {
    MatDataPreCheck(row, col);
    return data_[row][col];
  }

  const T &operator()(const size_t row, const size_t col) const {
    MatDataPreCheck(row, col);
    return data_[row][col];
  }

  // 获取行数
  inline size_t GetRows() const {
    return rows_;
  }

  // 获取列数
  inline size_t GetCols() const {
    return cols_;
  }

  // 获取元素总数
  inline size_t GetNums() const {
    return cols_ * rows_;
  }

  // 交换矩阵行数据
  ge::Status SwapRows(const size_t row1, const size_t row2) {
    // 处理无效列索引或相同列索引的情况
    if ((row1 >= rows_) || (row2 >= rows_)) {
      GELOGE(ge::PARAM_INVALID, "Invalid row1 indices = %zu or identical row2 indices = %zu.", row1, row2);
      return ge::FAILED;
    }
    if (row1 == row2) {
      return ge::SUCCESS;
    }

    for (size_t i = 0U; i < cols_; ++i) {
      std::swap(data_[row1][i], data_[row2][i]);
    }
    return ge::SUCCESS;
  }

  // 获取连续行子矩阵
  ge::Status Rows(const size_t row1, const size_t row2, MatData &mat) const {
    mat.rows_ = 0U;
    mat.cols_ = 0U;
    mat.real_data_ = nullptr;
    mat.data_ = nullptr;
    if ((row1 >= rows_) || (row2 >= rows_)) {
      GELOGE(ge::PARAM_INVALID, "Invalid row1 indices = %zu or identical row2 indices = %zu.", row1, row2);
      return ge::FAILED;
    }
    size_t begin = 0U;
    size_t end = 0U;
    if (row1 >= row2) {
      begin = row2;
      end = row1;
    } else {
      begin = row1;
      end = row2;
    }
    mat.cols_ = cols_;
    mat.rows_ = end - begin + 1U;
    mat.data_ = data_ + begin;
    mat.real_data_ = nullptr;
    return ge::SUCCESS;
  }

  ge::Status Col(const size_t col, std::vector<T> &col_data) const {
    if (col >= cols_) {
      GELOGE(ge::PARAM_INVALID, "Invalid col indices = %zu.", col);
      return ge::FAILED;
    }
    for (size_t i = 0U; i < rows_; ++i) {
      col_data.push_back(data_[i][col]);
    }
    return ge::SUCCESS;
  }

  ge::Status Row(const size_t row, std::vector<T> &row_data) {
    if (row >= rows_) {
      GELOGE(ge::PARAM_INVALID, "Invalid row indices = %zu.", row);
      return ge::FAILED;
    }
    for (size_t i = 0U; i < cols_; ++i) {
      row_data.push_back(data_[row][i]);
    }
    return ge::SUCCESS;
  }

  void PrintMat() const {
    if (data_ == nullptr || real_data_ == nullptr) {
      GELOGE(ge::PARAM_INVALID, "matrix data is not initialized.");
      return;
    }

    GELOGI("matrix data (rows: %zu, cols: %zu):", rows_, cols_);
    std::string str;
    for (size_t i = 0U; i < rows_; ++i) {
      for (size_t j = 0U; j < cols_; ++j) {
        str += std::to_string(data_[i][j]) + ",";
      }
      str += "\n";
    }
    GELOGI("%s", str.c_str());
  }

  void PrintMatToFile(const std::string &file_path) const {
    if (data_ == nullptr || real_data_ == nullptr) {
      GELOGE(ge::PARAM_INVALID, "matrix data is not initialized.");
      return;
    }
    char realpath_file[PATH_MAX] = {0x00};
    auto ret = realpath(file_path.c_str(), realpath_file);
    if (ret == nullptr) {
      GELOGE(ge::FAILED, "failed to get real path of file: %s", file_path.c_str());
      return;
    }
    std::ofstream out_file(realpath_file);
    if (!out_file.is_open()) {
      GELOGE(ge::FAILED, "failed to open file: %s", file_path.c_str());
      return;
    }

    GELOGI("matrix data (rows: %zu, cols: %zu):", rows_, cols_);
    for (size_t i = 0U; i < rows_; ++i) {
      for (size_t j = 0U; j < cols_; ++j) {
        out_file << data_[i][j] << ",";
      }
      out_file << "\n";
    }
    out_file.close();
    GELOGI("matrix data successfully written to file: %s", file_path.c_str());
  }

  /**
   * 用于将字符串按指定分隔符分割成多个子字符串
   *
   * @param s 需要分割的字符串
   * @param delimiter 分隔符
   * @return 分割后的子字符串列表
   */
  static std::vector<std::string> SplitString(const std::string &line, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    size_t start = line.find_first_not_of(',');
    size_t end = line.find_last_not_of(',');
    if ((start == std::string::npos) || (end == std::string::npos)) {
      return tokens;
    }
    std::string sub_str = line.substr(start, end - start + 1);
    std::istringstream token_stream(sub_str);

    while (std::getline(token_stream, token, delimiter)) {
      // 去除前后空格
      token.erase(0, token.find_first_not_of(" \t\n\r\f\v"));
      token.erase(token.find_last_not_of(" \t\n\r\f\v") + 1);
      if (token.size() == 0U) {
        continue;
      }
      tokens.push_back(token);
    }
    return tokens;
  }

  /**
   * 用于解析CSV文件，并将解析后的数据存储到 MatData 对象中
   *
   * @param file_name 需要解析的CSV文件名
   * @param mat_data 存储解析结果的矩阵数据结构
   * @return 操作状态，成功返回SUCCESS，失败返回FAILED
   */
  static ge::Status ParseCSV(const std::string &file_name, MatData<T> &mat_data) {
    std::ifstream file(file_name);
    if (!file.is_open()) {
      GELOGE(ge::PARAM_INVALID, "open file = %s failed.", file_name.c_str());
      return ge::FAILED;
    }

    std::string line;
    size_t row = 0U;
    size_t col = 0U;
    std::vector<T> temp_data;
    while (std::getline(file, line)) {
      if (line[0] == '@' || line[0] == '\n') {
        continue;
      }
      if (line.size() == 0U) {
        continue;
      }
      std::vector<std::string> fields = SplitString(line, ',');
      for (const auto &field : fields) {
        double num = std::stod(field);
        temp_data.push_back(num);
      }
      col = fields.size();
      row++;
    }

    MatData<T> data(row, col);
    for (size_t i = 0U; i < row; ++i) {
      for (size_t j = 0U; j < col; ++j) {
        data(i, j) = temp_data[i * col + j];
      }
    }
    mat_data = std::move(data);
    file.close();
    return ge::SUCCESS;
  }

 private:
  void FreeData() {
    rows_ = 0U;
    cols_ = 0U;
    if (data_ != nullptr) {
      delete[] data_;
      data_ = nullptr;
    }
    if (real_data_ != nullptr) {
      delete[] real_data_;
      real_data_ = nullptr;
    }
  }

  void MatDataDepthCopy(const MatData &other) {
    if ((other.data_ == nullptr) || (other.real_data_ == nullptr)) {
      GELOGE(ge::MEMALLOC_FAILED, "invalid mat data info.");
      throw std::invalid_argument("no data copy.");
    }
    rows_ = other.rows_;
    cols_ = other.cols_;

    data_ = new (std::nothrow) T *[rows_];
    if (data_ == nullptr) {
      GELOGE(ge::MEMALLOC_FAILED, "data alloc failed.");
      throw std::invalid_argument("new failed.");
    }
    real_data_ = new (std::nothrow) T[rows_ * cols_];
    if (real_data_ == nullptr) {
      delete[] data_;
      data_ = nullptr;
      GELOGE(ge::MEMALLOC_FAILED, "real_data_ alloc failed.");
      throw std::invalid_argument("new failed.");
    }
    for (size_t i = 0U; i < rows_; ++i) {
      data_[i] = &real_data_[i * cols_];
    }
    auto size = rows_ * cols_ * sizeof(T);
    const auto ret = memcpy_s(real_data_, size, other.real_data_, size);
    if (ret != EOK) {
      GELOGE(ge::FAILED, "mem copy failed, ret = %d.", ret);
      FreeData();
      throw std::invalid_argument("copy data failed.");
    }
  }

  void MatDataPreCheck(const size_t row, const size_t col) const {
    if ((row >= rows_) || (col >= cols_)) {
      GELOGE(ge::PARAM_INVALID, "input index err, row = %zu, col = %zu.", row, col);
      throw std::invalid_argument("error input, row: " + std::to_string(row) + " > " + std::to_string(rows_) +
                                  "or col: " + std::to_string(col) + " > " + std::to_string(cols_));
    }
    if (data_ == nullptr) {
      GELOGE(ge::PARAM_INVALID, "data alloc failed.");
      throw std::invalid_argument("no created data.");
    }
  }

 private:
  size_t rows_{0U};        // 矩阵的行数
  size_t cols_{0U};        // 矩阵的列数
  T **data_{nullptr};      // 指向动态分配的二维数组的指针
  T *real_data_{nullptr};  // 实际存储的数据
};
}  // namespace att
#endif