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

#ifndef ATT_CODE_PRINTER_H_
#define ATT_CODE_PRINTER_H_

#include <fstream>
#include <string>

namespace att {
class CodePrinter {
 public:
  CodePrinter(const std::string &file_path) {
    outfile_.open(file_path.c_str(), std::ios::out);
  }
  ~CodePrinter() {
    outfile_.close();
  }
  void Print(const std::string &code) {
    outfile_ << code << "\n";
  }
 private:
  std::ofstream outfile_;
};
} // namespace att
#endif