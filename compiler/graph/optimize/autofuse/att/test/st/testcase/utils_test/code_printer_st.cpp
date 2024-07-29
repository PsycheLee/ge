#include <gtest/gtest.h>
#include <fstream>
#include <sstream>
#include <iostream>
#include <string>
#include <cstdio>
#include "util/code_printer.h"

using namespace att;
class CodeprinterTest: public testing::Test {
 public:
  // 前处理：创建一个测试用的空文件
  void SetUp() override {}
  // 后处理：删除测试文件
  void TearDown() override {}
};

TEST_F(CodeprinterTest, test_code_printer){
  CodePrinter code_printer;
  code_printer.AddInclude("iostream");
  code_printer.AddNamespaceBegin("std");
  code_printer.DefineClassBegin("MyPrinter");
  code_printer.DefineFuncBegin("void", "Out", "const std::string& str");
  code_printer.AddLine("cout << str << endl;");
  code_printer.DefineFuncEnd();
  code_printer.DefineClassEnd();
  code_printer.DefineFuncBegin("int", "main", "");
  code_printer.AddLine("MyPrinter printer;");
  code_printer.AddLine("printer.Out(\"Hello world.\");");
  code_printer.DefineFuncEnd();
  code_printer.AddNamespaceEnd("std");
  code_printer.SaveToFile("print_test.cpp");
  auto file_content = code_printer.GetOutputStr();
  EXPECT_TRUE(!file_content.empty());
  code_printer.Reset();
  file_content = code_printer.GetOutputStr();
  EXPECT_TRUE(file_content.empty());
  auto res = std::remove("print_test.cpp");
  EXPECT_TRUE(res == 0);
}
