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

namespace att {
  class CodePrinter {
  public:
    std::string OutputFilePath;
    explicit CodePrinter(std::string FilePath){
      OutputFilePath = FilePath;
    }
    void AddInclude(const std::string& IncludeName);
    void AddNamespaceBegin(const std::string& Namespacename);
    void AddNamespaceEnd(const std::string& NamespaceName);
    void AddClassBegin(const std::string& Classname);
    void AddClassEnd();
    void AddSubClassBegin(const std::string& SubClassName, const std::string& Permission, const std::string& ParentClassName);
    void AddSubClassEnd();
    void AddStructBegin(const std::string& StructName);
    void AddStructEnd();
    void AddFuncBegin(const std::string& ReturnType, const std::string& FuncName, const std::string& ParaName);
    void AddFuncEnd();
    void EnterAddLine(const std::string& InputString);
    void AddLine(const std::string& InputString);
    void AddLineEnter(const std::string& InputString);
    void EnterAddLineEnter(const std::string& InputString);
    void AppendFile(const std::string& InputFilePath);
    void CoverFile(const std::string& InputFilePath);
  };
} //namespace att

#endif  // ATT_CODE_PRINTER_H_