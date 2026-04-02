/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <vector>

#include "common/env_path.h"
#include "common/path_utils.h"
#include "graph/utils/file_utils.h"
#include "mmpa/mmpa_api.h"
#include "runtime/mem.h"
#include "file_const_loader.h"

namespace ge {
namespace {
std::string GetParentDir(const std::string &file_path) {
  size_t slash = file_path.find_last_of('/');
  if (slash == std::string::npos) {
    return "";
  }
  if (slash == 0U) {
    return "/";
  }
  return file_path.substr(0U, slash);
}

void WriteBinaryFile(const std::string &file_path, const std::vector<uint8_t> &content) {
  const auto parent_dir = GetParentDir(file_path);
  ASSERT_EQ(CreateDir(parent_dir), 0);
  std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(ofs.is_open());
  ofs.write(reinterpret_cast<const char *>(content.data()), static_cast<std::streamsize>(content.size()));
  ASSERT_TRUE(ofs.good());
}
}  // namespace

class FileConstLoaderUt : public testing::Test {
 protected:
  void SetUp() override {
    test_dir_ = EnvPath().GetOrCreateCaseTmpPath("FileConstLoaderUt");
  }

  void TearDown() override {
    EnvPath().RemoveRfCaseTmpPath("FileConstLoaderUt");
  }

  std::string test_dir_;
};

TEST_F(FileConstLoaderUt, resolve_weight_dir_prefers_weight_path) {
  const auto weight_dir = PathUtils::Join({test_dir_, "weights"});
  ASSERT_EQ(CreateDir(weight_dir), 0);
  ge::ModelData model_data;
  model_data.weight_path = weight_dir;
  model_data.om_path = PathUtils::Join({test_dir_, "model.om2"});
  std::string resolved_weight_dir;
  ASSERT_EQ(gert::ResolveFileConstWeightDir(model_data, resolved_weight_dir), SUCCESS);
  EXPECT_EQ(resolved_weight_dir, ge::RealPath(weight_dir.c_str()) + "/");
}

TEST_F(FileConstLoaderUt, resolve_weight_dir_from_om_path) {
  const auto om_path = PathUtils::Join({test_dir_, "test.om2"});
  WriteBinaryFile(om_path, {1U, 2U, 3U, 4U});
  ge::ModelData model_data;
  model_data.om_path = om_path;
  std::string resolved_weight_dir;
  ASSERT_EQ(gert::ResolveFileConstWeightDir(model_data, resolved_weight_dir), SUCCESS);
  EXPECT_EQ(resolved_weight_dir, test_dir_ + "/weight/");
}

TEST_F(FileConstLoaderUt, build_user_map_and_prepare_individual_from_user_mem_ok) {
  std::vector<uint8_t> user_mem{7U, 8U, 9U, 10U};
  std::vector<ge::FileConstantMem> mems{{"fc.bin", user_mem.data(), user_mem.size()}};
  std::map<std::string, ge::FileConstantMem> file_name_to_mem;
  ASSERT_EQ(gert::BuildUserFileConstMemMap(mems, file_name_to_mem), SUCCESS);
  gert::Om2ConstItem const_item;
  const_item.external = "INDIVIDUAL";
  const_item.file_name = "fc.bin";
  const_item.offset = 1U;
  const_item.size = 2U;
  gert::FileConstContext ctx;
  ctx.user_file_const_mems = &file_name_to_mem;
  void *const_addr = nullptr;
  ASSERT_EQ(gert::PrepareIndividualConst(const_item, ctx, const_addr), SUCCESS);
  ASSERT_NE(const_addr, nullptr);
  EXPECT_EQ(*(static_cast<uint8_t *>(const_addr)), 8U);
}

TEST_F(FileConstLoaderUt, prepare_individual_from_file_ok) {
  const auto weight_dir = PathUtils::Join({test_dir_, "weight"});
  const auto file_path = PathUtils::Join({weight_dir, "fc.bin"});
  WriteBinaryFile(file_path, {11U, 12U, 13U, 14U});
  gert::Om2ConstItem const_item;
  const_item.external = "INDIVIDUAL";
  const_item.file_name = "fc.bin";
  const_item.offset = 1U;
  const_item.size = 2U;
  std::vector<void *> owned_buffers;
  gert::FileConstContext ctx;
  ctx.weight_dir = weight_dir + "/";
  ctx.owned_buffers = &owned_buffers;
  void *const_addr = nullptr;
  ASSERT_EQ(gert::PrepareIndividualConst(const_item, ctx, const_addr), SUCCESS);
  ASSERT_NE(const_addr, nullptr);
  ASSERT_EQ(owned_buffers.size(), 1U);
  EXPECT_EQ(*(static_cast<uint8_t *>(const_addr)), 12U);
  (void)rtFree(owned_buffers[0]);
}

TEST_F(FileConstLoaderUt, prepare_combined_from_user_mem_ok) {
  std::vector<uint8_t> user_mem{17U, 18U, 19U, 20U};
  std::vector<ge::FileConstantMem> mems{{"combined.bin", user_mem.data(), user_mem.size()}};
  std::map<std::string, ge::FileConstantMem> file_name_to_mem;
  ASSERT_EQ(gert::BuildUserFileConstMemMap(mems, file_name_to_mem), SUCCESS);
  gert::Om2ConstItem const_item;
  const_item.external = "COMBINED";
  const_item.file_name = "combined.bin";
  const_item.offset = 1U;
  const_item.size = 2U;
  gert::FileConstContext ctx;
  ctx.user_file_const_mems = &file_name_to_mem;
  void *const_addr = nullptr;
  ASSERT_EQ(gert::PrepareCombinedConst(const_item, ctx, const_addr), SUCCESS);
  ASSERT_NE(const_addr, nullptr);
  EXPECT_EQ(*(static_cast<uint8_t *>(const_addr)), 18U);
}

TEST_F(FileConstLoaderUt, prepare_combined_from_file_reuse_base_ok) {
  const auto weight_dir = PathUtils::Join({test_dir_, "weight"});
  const auto file_path = PathUtils::Join({weight_dir, "combined.bin"});
  WriteBinaryFile(file_path, {21U, 22U, 23U, 24U});
  std::vector<void *> owned_buffers;
  std::map<std::string, void *> combined_file_bases;
  std::map<std::string, size_t> combined_file_sizes;
  std::mutex combined_mutex;
  gert::FileConstContext ctx;
  ctx.weight_dir = weight_dir + "/";
  ctx.combined_file_bases = &combined_file_bases;
  ctx.combined_file_sizes = &combined_file_sizes;
  ctx.combined_mutex = &combined_mutex;
  ctx.owned_buffers = &owned_buffers;

  gert::Om2ConstItem const_item0;
  const_item0.external = "COMBINED";
  const_item0.file_name = "combined.bin";
  const_item0.offset = 0U;
  const_item0.size = 2U;
  void *const_addr0 = nullptr;
  ASSERT_EQ(gert::PrepareCombinedConst(const_item0, ctx, const_addr0), SUCCESS);
  ASSERT_NE(const_addr0, nullptr);

  gert::Om2ConstItem const_item1;
  const_item1.external = "COMBINED";
  const_item1.file_name = "combined.bin";
  const_item1.offset = 1U;
  const_item1.size = 2U;
  void *const_addr1 = nullptr;
  ASSERT_EQ(gert::PrepareCombinedConst(const_item1, ctx, const_addr1), SUCCESS);
  ASSERT_NE(const_addr1, nullptr);

  ASSERT_EQ(owned_buffers.size(), 1U);
  EXPECT_EQ(*(static_cast<uint8_t *>(const_addr0)), 21U);
  EXPECT_EQ(*(static_cast<uint8_t *>(const_addr1)), 22U);
  EXPECT_EQ(static_cast<uint8_t *>(const_addr1) - static_cast<uint8_t *>(const_addr0), 1);
  (void)rtFree(owned_buffers[0]);
}
}  // namespace ge
