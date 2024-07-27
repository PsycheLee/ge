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
#include <gtest/gtest.h>
#include "util/code_printer.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <string>
namespace att
{
    class CodeprinterTest: public testing::Test {
    public:
        // 前处理：创建一个测试用的空文件
        void SetUp() override {
            std::string filename = "testfile.cpp";  //在build路径中生成
            std::ofstream outfile;
            outfile.open(filename, std::ios::trunc);
            if (outfile.is_open()){
                std::cout << "文件创建成功：" << filename << std::endl;
                outfile.close();
            }
            else{
                std::cerr << "无法创建文件：" << filename << std::endl;
            }
        }
        // 后处理：删除测试文件
        void TearDown() override {
            std::string filename = "testfile.cpp";
            if (std::remove(filename.c_str()) == 0){
                std::cout << "文件删除成功：" << filename << std::endl;
            }
            else{
                std::cerr << "无法删除文件：" << filename <<std::endl;
            }
        }
    };

    TEST_F(CodeprinterTest, AddIncludeTest){
        const std::string content = "#include <stdio>";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddInclude("stdio");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddNamespaceBeginTest){
        const std::string content = "namespace std {";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddNamespaceBegin("std");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddNamespaceEndTest){
        const std::string content = "} // namespace std";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddNamespaceEnd("std");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddClassBeginTest){
        const std::string content = "class CodePrinter {";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddClassBegin("CodePrinter");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddClassEndTest){
        const std::string content = "};";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddClassEnd();
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddSubClassBeginTest){
        const std::string content = "class Boy:public Person{";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddSubClassBegin("Boy", "public", "Person");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddSubClassEndTest){
        const std::string content = "};";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddSubClassEnd();
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddStructBeginTest){
        const std::string content = "struct Student {";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddStructBegin("Student");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddStructEndTest){
        const std::string content = "}";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddStructEnd();
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddFuncBeginTest){
        const std::string content = "int main(){";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddFuncBegin("int", "main", "");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddFuncEndTest){
        const std::string content = "}";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddFuncEnd();
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        if (infile.is_open()){
            std::getline(infile, file_content);
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, EnterAddLineTest){
        const std::string content = "print(\"helloworld\")";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.EnterAddLine("print(\"helloworld\")");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        std::string line;
        if (infile.is_open()){
            while (std::getline(infile, line)){
                file_content += line;
            }
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddLineTest){
        //要添加的字符串
        const std::string content = "Hello, world!";
        //待调用的测试函数
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddLine("Hello, world!");
        //读取文件内容并判断是否和添加内容一致
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        std::string line;
        if (infile.is_open()){
            while (std::getline(infile, line)){
                file_content += line;
            }
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AddLineEnterTest){
        const std::string content = "print(\"helloworld\")";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddLineEnter("print(\"helloworld\")");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        std::string line;
        if (infile.is_open()){
            while (std::getline(infile, line)){
                file_content += line;
            }
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, EnterAddLineEnterTest){
        const std::string content = "print(\"helloworld\")";
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.EnterAddLineEnter("print(\"helloworld\")");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        std::string line;
        if (infile.is_open()){
            while (std::getline(infile, line)){
                file_content += line;
            }
            infile.close();
        }
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, AppendFileTest){
        const std::string content = "hello, world.hello, ascendc.";
        std::ofstream outfile("originfile.txt");
        if (outfile.is_open()){
            outfile << "hello, ascendc.";
            outfile.close();
        }
        else{
            std::cout << "Error creating file";
        }
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddLineEnter("hello, world.");
        CodePrinter1.AppendFile("originfile.txt");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        std::string line;
        if (infile.is_open()){
            while (std::getline(infile, line)){
                file_content += line;
            }
            infile.close();
        }
        std::remove("originfile.txt");
        EXPECT_EQ(content, file_content);
    }

    TEST_F(CodeprinterTest, CoverFileTest){
        const std::string content = "hello, ascendc.";
        std::ofstream outfile("originfile.txt");
        if (outfile.is_open()){
            outfile << "hello, ascendc.";
            outfile.close();
        }
        else{
            std::cout << "Error creating file";
        }
        CodePrinter CodePrinter1("testfile.cpp");
        CodePrinter1.AddLineEnter("hello, world.");
        CodePrinter1.CoverFile("originfile.txt");
        std::ifstream infile("testfile.cpp");
        std::string file_content;
        std::string line;
        if (infile.is_open()){
            while (std::getline(infile, line)){
                file_content += line;
            }
            infile.close();
        }
        std::remove("originfile.txt");
        EXPECT_EQ(content, file_content);
    }
} //namespace