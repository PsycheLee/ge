/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 * 
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 * http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include "code_printer.h"
namespace att {
void CodePrinter::AddInclude(const std::string& IncludeName){
    std::string IncludeLine = "#include <" + IncludeName + ">";
    AddLineEnter(IncludeLine);
    return;
}
void CodePrinter::AddNamespaceBegin(const std::string& NamespaceName){
    std::string NamespaceLine = "namespace " + NamespaceName + " {";
    AddLineEnter(NamespaceLine);
    return;
}
void CodePrinter::AddNamespaceEnd(const std::string& NamespaceName){
    std::string NamespaceEndLine = "} // namespace " + NamespaceName;
    AddLineEnter(NamespaceEndLine);
    return;
}
void CodePrinter::AddClassBegin(const std::string& ClassName){
    std::string ClassLine = "class " + ClassName + " {";
    AddLineEnter(ClassLine);
    return;
}
void CodePrinter::AddClassEnd(){
    AddLineEnter("};");
    return;
}
void CodePrinter::AddSubClassBegin(const std::string& SubClassName, const std::string& Permission, const std::string& ParentClassName){
    std::string SubClassLine = "class " + SubClassName + ":" + Permission + " " + ParentClassName + "{";
    AddLineEnter(SubClassLine);
    return;
}
void CodePrinter::AddSubClassEnd(){
    AddLineEnter("};");
    return;
}
void CodePrinter::AddStructBegin(const std::string& StructName){
    std::string StructLine = "struct " + StructName + " {";
    AddLineEnter(StructLine);
    return;
}
void CodePrinter::AddStructEnd(){
    AddLineEnter("}");
}
void CodePrinter::AddFuncBegin(const std::string& ReturnType, const std::string& FuncName, const std::string& ParaName){
    std::string FuncLine = ReturnType + " " + FuncName + "(" + ParaName + ")" + "{";
    AddLineEnter(FuncLine);
    return;
}
void CodePrinter::AddFuncEnd(){
    AddLineEnter("}");
    return;
}
void CodePrinter::EnterAddLine(const std::string& InputString){
    std::string InputString1 = "\n" + InputString;
    std::ofstream outputFile(OutputFilePath, std::ios_base::app);
    if (outputFile.is_open()){
        outputFile << InputString1;
        outputFile.close();
        std::cout << "String appended to file with enter at beginning successfully." << std::endl;
    }
    else{
        std::cout << "Cannot open the File" << std::endl;
    }
    return;
}
void CodePrinter::AddLine(const std::string& InputString){
    std::ofstream outputFile(OutputFilePath, std::ios_base::app);
    if (outputFile.is_open()){
        outputFile << InputString;
        outputFile.close();
        std::cout << "String appended to file without enter successfully" << std::endl;
    }
    else{
        std::cout << "Canmnot open the File" << std::endl;
    }
}
void CodePrinter::AddLineEnter(const std::string& InputString){
    std::string InputString1 = InputString + "\n";
    std::ofstream outputFile(OutputFilePath, std::ios_base::app);
    if (outputFile.is_open()){
        outputFile << InputString1;
        outputFile.close();
        std::cout << "String appended to file with enter at the end successfully." << std::endl;
    }
    else{
        std::cout << "Cannot open the File" << std::endl;
    }
    return;
}
void CodePrinter::EnterAddLineEnter(const std::string& InputString){
    std::string InputString1 = "\n" + InputString + "\n";
    std::ofstream outputFile(OutputFilePath, std::ios_base::app);
    if (outputFile.is_open()){
        outputFile << InputString1;
        outputFile.close();
        std::cout << "String appended to file with enter at both beginning and end successfully." << std::endl;
    }
    else{
        std::cout << "Cannot open the File" << std::endl;
    }
    return;
}
void CodePrinter::AppendFile(const std::string& InputFilePath){
    std::ifstream InputFile(InputFilePath);
    std::ofstream OutputFile(OutputFilePath, std::ios::app);
    if(InputFile.is_open() && OutputFile.is_open()){
        std::string line;
        while(std::getline(InputFile, line)){
            OutputFile << line << std::endl;
        }
        std::cout << "File appended successfully!" << std::endl;
    }
    else{
        std::cerr << "Error opening files!" << std::endl;
    }
    InputFile.close();
    OutputFile.close();
    return;
}
void CodePrinter::CoverFile(const std::string& InputFilePath){
    std::ifstream InputFile(InputFilePath);
    std::ofstream OutputFile(OutputFilePath);
    if(InputFile.is_open() && OutputFile.is_open()){
        std::string line;
        while(std::getline(InputFile, line)){
            OutputFile << line << std::endl;
        }
        std::cout << "File overwritten successfully!" << std::endl;
    }
    else{
        std::cerr << "Error opening files!" << std::endl;
    }
    InputFile.close();
    OutputFile.close();
    return;
}
} //namespace att