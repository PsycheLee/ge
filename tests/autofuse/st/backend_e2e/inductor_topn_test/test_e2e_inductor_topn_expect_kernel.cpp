/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "tikicpulib.h"
#include "autofuse_tiling_data.h"

struct ResLimit {
  uint32_t valid_num = 0;
  uint32_t aiv_num = 0;
  uint32_t aic_num = 0;
  uint32_t ub_size = 0;
  uint32_t resv[10];
};

extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, uint32_t s2, AutofuseTilingData *tiling,
                                   uint32_t *workspace_size, uint32_t *block_dim, ResLimit *res_limit = nullptr);
extern "C" int64_t GenerateTopnSolutions(int64_t s0, int64_t s1, int64_t s2,
                                          const std::vector<std::map<std::string, std::string>> &input_configs,
                                          int64_t topn,
                                          std::vector<AutofuseTilingData> &tiling_datas,
                                          std::vector<int64_t> &workspaces,
                                          std::vector<int64_t> &block_dims, ResLimit *res_limit = nullptr);
std::string GetTilingRepr(const AutofuseTilingData *tiling_data);
extern "C" int64_t GetTilingKeyCount();

class E2EBackendInductorTopnCode : public testing::Test {
};

TEST_F(E2EBackendInductorTopnCode, GenerateTopnSolutionsReturnsAlignedOutputs) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  const std::vector<std::map<std::string, std::string>> input_configs;
  std::vector<AutofuseTilingData> tiling_datas;
  std::vector<int64_t> workspaces;
  std::vector<int64_t> block_dims;

  EXPECT_GE(GetTilingKeyCount(), 1);
  EXPECT_EQ(GenerateTopnSolutions(32, 16, 16, input_configs, 2, tiling_datas, workspaces, block_dims, &res_limit), 0);
  ASSERT_FALSE(tiling_datas.empty());
  ASSERT_EQ(tiling_datas.size(), workspaces.size());
  ASSERT_EQ(tiling_datas.size(), block_dims.size());
  const auto repr = GetTilingRepr(&tiling_datas[0]);
  EXPECT_FALSE(repr.empty());
  EXPECT_EQ(repr, std::string("AutofuseTilingData{") +
                       ".block_dim=" + std::to_string(block_dims[0]) +
                       ",.corenum=48,.ub_size=196608,.hbm_size=0,.workspace1=" +
                       std::to_string(workspaces[0]) + ",.tiling_key=" +
                       std::to_string(tiling_datas[0].get_tiling_key()) + "}");
  ASSERT_GE(tiling_datas.size(), 2U);
  EXPECT_NE(GetTilingRepr(&tiling_datas[1]), repr);
}

TEST_F(E2EBackendInductorTopnCode, GenerateTopnSolutionsTopnOneShouldKeepOnlyDefaultOutputs) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  const std::vector<std::map<std::string, std::string>> input_configs;
  std::vector<AutofuseTilingData> tiling_datas;
  std::vector<int64_t> workspaces;
  std::vector<int64_t> block_dims;

  EXPECT_EQ(GenerateTopnSolutions(32, 16, 16, input_configs, 1, tiling_datas, workspaces, block_dims, &res_limit), 0);
  ASSERT_EQ(tiling_datas.size(), 1U);
  ASSERT_EQ(tiling_datas.size(), workspaces.size());
  ASSERT_EQ(tiling_datas.size(), block_dims.size());
  EXPECT_FALSE(GetTilingRepr(&tiling_datas[0]).empty());
}

TEST_F(E2EBackendInductorTopnCode, GenerateTopnSolutionsShouldKeepDefaultAtIndexZeroAndNotPadCandidates) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  const std::vector<std::map<std::string, std::string>> input_configs;
  std::vector<AutofuseTilingData> tiling_datas;
  std::vector<int64_t> workspaces;
  std::vector<int64_t> block_dims;

  constexpr int64_t requested_topn = 8;
  EXPECT_EQ(GenerateTopnSolutions(32, 16, 16, input_configs, requested_topn, tiling_datas, workspaces, block_dims, &res_limit), 0);
  ASSERT_FALSE(tiling_datas.empty());
  ASSERT_EQ(tiling_datas.size(), workspaces.size());
  ASSERT_EQ(tiling_datas.size(), block_dims.size());
  EXPECT_LE(static_cast<int64_t>(tiling_datas.size()), requested_topn);
  const auto default_repr = GetTilingRepr(&tiling_datas[0]);
  EXPECT_FALSE(default_repr.empty());
  for (size_t i = 1; i < tiling_datas.size(); ++i) {
    EXPECT_NE(GetTilingRepr(&tiling_datas[i]), default_repr);
  }
}

TEST_F(E2EBackendInductorTopnCode, AutofuseTilingReturnsBlockDimAndWorkspace) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  AutofuseTilingData tiling_data;
  uint32_t workspace_size = 0;
  uint32_t block_dim = 0;

  EXPECT_EQ(AutofuseTiling(32, 16, 16, &tiling_data, &workspace_size, &block_dim, &res_limit), 0);
  EXPECT_EQ(block_dim, 48);
  EXPECT_EQ(block_dim, tiling_data.get_block_dim());
  EXPECT_EQ(tiling_data.get_ub_size(), res_limit.ub_size);
  EXPECT_GE(workspace_size, 0U);
}
