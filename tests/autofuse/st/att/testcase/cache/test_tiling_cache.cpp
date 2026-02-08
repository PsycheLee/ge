/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <string>
#include <array>
#include "generator/cache/tiling_cache_code_gen.h"
#include "generator/cache/operator_level_cache_gen.h"
#include "generator/cache/group_level_cache_gen.h"
#include "common/code_printer.h"

using namespace att;
using namespace att::cache;

class TestTilingCacheCodeGen : public ::testing::Test {
 public:
  static void SetUpTestCase() {
    std::cout << "TilingCache test begin." << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "TilingCache test end." << std::endl;
  }

  void SetUp() override {
    code_printer_ = new ge::CodePrinter();
  }

  void TearDown() override {
    delete code_printer_;
    code_printer_ = nullptr;
  }

  ge::CodePrinter* code_printer_;
};

// 测试 FixedSizeHashMap 模板代码生成
TEST_F(TestTilingCacheCodeGen, test_gen_hash_map_template) {
  TilingCacheCodeGen gen;

  std::string template_code = gen.GenHashMapTemplate(4, 16, "int");

  // 验证生成的模板代码包含关键元素
  EXPECT_TRUE(template_code.find("template <size_t KEY_SIZE, size_t CAPACITY, typename VALUE_TYPE>") != std::string::npos);
  EXPECT_TRUE(template_code.find("class FixedSizeHashMap") != std::string::npos);
  EXPECT_TRUE(template_code.find("Hash") != std::string::npos);
  EXPECT_TRUE(template_code.find("Find") != std::string::npos);
  EXPECT_TRUE(template_code.find("Insert") != std::string::npos);
  EXPECT_TRUE(template_code.find("Erase") != std::string::npos);
  EXPECT_TRUE(template_code.find("Clear") != std::string::npos);
}

// 测试常量定义生成
TEST_F(TestTilingCacheCodeGen, test_gen_constant_defs) {
  TilingCacheCodeGen gen;

  gen.GenConstantDefs(*code_printer_, 8);

  std::string output = code_printer_->GetOutputStr();

  EXPECT_TRUE(output.find("constexpr size_t kInputShapeSize = 8") != std::string::npos);
  EXPECT_TRUE(output.find("constexpr size_t kOperatorCacheCapacity = 24") != std::string::npos);
  EXPECT_TRUE(output.find("constexpr double kLoadFactorThreshold = 0.8") != std::string::npos);
}

// 测试 Hash 函数生成
TEST_F(TestTilingCacheCodeGen, test_gen_hash_function) {
  TilingCacheCodeGen gen;

  std::string hash_func = gen.GenHashFunction();

  EXPECT_TRUE(hash_func.find("size_t Hash") != std::string::npos);
  EXPECT_TRUE(hash_func.find("0x9e3779b9") != std::string::npos);
  EXPECT_TRUE(hash_func.find("hash ^= value") != std::string::npos);
}

// 测试 FindIndex 函数生成
TEST_F(TestTilingCacheCodeGen, test_gen_find_index_function) {
  TilingCacheCodeGen gen;

  std::string find_index_func = gen.GenFindIndexFunction();

  EXPECT_TRUE(find_index_func.find("size_t FindIndex") != std::string::npos);
  EXPECT_TRUE(find_index_func.find("KEY_SIZE") != std::string::npos);
  EXPECT_TRUE(find_index_func.find("CAPACITY") != std::string::npos);
}

// 测试 OperatorLevelCacheGen GenFixedSizeHashMapDef
TEST_F(TestTilingCacheCodeGen, test_operator_level_gen_hash_map_def) {
  OperatorLevelCacheGen gen;

  ge::Status status = gen.GenFixedSizeHashMapDef(*code_printer_);

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("template <size_t KEY_SIZE, size_t CAPACITY, typename VALUE_TYPE>") != std::string::npos);
}

// 测试 OperatorLevelCacheGen GenGroupCacheTypes
TEST_F(TestTilingCacheCodeGen, test_operator_level_gen_cache_types) {
  OperatorLevelCacheGen gen;

  ge::Status status = gen.GenGroupCacheTypes(*code_printer_, 6, 32);

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("constexpr size_t kInputShapeSize = 6") != std::string::npos);
  EXPECT_TRUE(output.find("using OperatorLevelCache") != std::string::npos);
  EXPECT_TRUE(output.find("FixedSizeHashMap<kInputShapeSize, kOperatorCacheCapacity,") != std::string::npos);
}

// 测试 OperatorLevelCacheGen GenOperatorCacheTypes
TEST_F(TestTilingCacheCodeGen, test_operator_level_gen_operator_cache_types) {
  OperatorLevelCacheGen gen;

  ge::Status status = gen.GenOperatorCacheTypes(*code_printer_, "TestTilingData");

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("using OperatorLevelCache = FixedSizeHashMap<kInputShapeSize, kOperatorCacheCapacity, TestTilingData>") != std::string::npos);
}

// 测试 OperatorLevelCacheGen GenOperatorCacheFunctions
TEST_F(TestTilingCacheCodeGen, test_operator_level_gen_cache_functions) {
  OperatorLevelCacheGen gen;

  ge::Status status = gen.GenOperatorCacheFunctions(*code_printer_, "TestTilingData");

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("FindOperatorCache") != std::string::npos);
  EXPECT_TRUE(output.find("SaveOperatorCache") != std::string::npos);
  EXPECT_TRUE(output.find("TestTilingData& tiling_data") != std::string::npos);
}

// 测试 OperatorLevelCacheGen GenCacheSwitchCode
TEST_F(TestTilingCacheCodeGen, test_operator_level_gen_cache_switch) {
  OperatorLevelCacheGen gen;

  ge::Status status = gen.GenCacheSwitchCode(*code_printer_);

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("IsCacheEnabled") != std::string::npos);
  EXPECT_TRUE(output.find("AUTOFUSE_DFX_FLAGS") != std::string::npos);
  EXPECT_TRUE(output.find("--disable_cache=true") != std::string::npos);
}

// 测试 GroupLevelCacheGen GenFixedSizeHashMapDef
TEST_F(TestTilingCacheCodeGen, test_group_level_gen_hash_map_def) {
  GroupLevelCacheGen gen;

  ge::Status status = gen.GenFixedSizeHashMapDef(*code_printer_);

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("template <size_t KEY_SIZE, size_t CAPACITY, typename VALUE_TYPE>") != std::string::npos);
}

// 测试 GroupLevelCacheGen GenGroupCacheTypes
TEST_F(TestTilingCacheCodeGen, test_group_level_gen_cache_types) {
  GroupLevelCacheGen gen;

  ge::Status status = gen.GenGroupCacheTypes(*code_printer_, 10, 64);

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("constexpr size_t kInputShapeSize = 10") != std::string::npos);
  EXPECT_TRUE(output.find("using GroupLevelCache") != std::string::npos);
  EXPECT_TRUE(output.find("FixedSizeHashMap<kInputShapeSize, 64, TilingDataCopy>") != std::string::npos);
}

// 测试 GroupLevelCacheGen GenGroupCacheFunctions
TEST_F(TestTilingCacheCodeGen, test_group_level_gen_cache_functions) {
  GroupLevelCacheGen gen;

  ge::Status status = gen.GenGroupCacheFunctions(*code_printer_, "TestTilingData");

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("FindGroupCache") != std::string::npos);
  EXPECT_TRUE(output.find("SaveGroupCache") != std::string::npos);
  EXPECT_TRUE(output.find("GetTilingData") != std::string::npos);
  EXPECT_TRUE(output.find("Group level cache hit") != std::string::npos);
}

// 测试 GroupLevelCacheGen GenCacheSwitchCode
TEST_F(TestTilingCacheCodeGen, test_group_level_gen_cache_switch) {
  GroupLevelCacheGen gen;

  ge::Status status = gen.GenCacheSwitchCode(*code_printer_);

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("IsCacheEnabled") != std::string::npos);
  EXPECT_TRUE(output.find("AUTOFUSE_DFX_FLAGS") != std::string::npos);
}

// 测试 TilingCacheContext 类生成
TEST_F(TestTilingCacheCodeGen, test_gen_tiling_cache_context) {
  OperatorLevelCacheGen gen;

  ge::Status status = gen.GenTilingCacheContext(*code_printer_, 8, "TestTilingData");

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();
  EXPECT_TRUE(output.find("class TilingCacheContext") != std::string::npos);
  EXPECT_TRUE(output.find("thread_local OperatorLevelCache operator_cache_") != std::string::npos);
  EXPECT_TRUE(output.find("GetOperatorCache") != std::string::npos);
  EXPECT_TRUE(output.find("IsCacheEnabled") != std::string::npos);
  EXPECT_TRUE(output.find("access_counts_") != std::string::npos);
  EXPECT_TRUE(output.find("kOperatorCacheCapacity") != std::string::npos);
}

// 测试 GenContextClass 私有方法
TEST_F(TestTilingCacheCodeGen, test_gen_context_class_contains_lru) {
  OperatorLevelCacheGen gen;

  // 通过调用 GenTilingCacheContext 间接测试 GenContextClass
  ge::Status status = gen.GenTilingCacheContext(*code_printer_, 6, "TestTilingData");

  EXPECT_EQ(status, ge::SUCCESS);
  std::string output = code_printer_->GetOutputStr();

  // 验证 LRU 老化机制相关代码
  EXPECT_TRUE(output.find("access_counts_") != std::string::npos);
  EXPECT_TRUE(output.find("min_count") != std::string::npos);
  EXPECT_TRUE(output.find("cache.Clear()") != std::string::npos);
}
