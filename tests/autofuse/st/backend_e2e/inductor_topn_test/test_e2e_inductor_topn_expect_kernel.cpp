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

extern "C" int64_t GenerateTopnSolutions(int64_t s0, int64_t s1, int64_t s2,
                                          const std::vector<std::map<std::string, std::string>> &input_configs,
                                          int64_t topn,
                                          std::vector<AutofuseTilingData> &tiling_datas,
                                          std::vector<int64_t> &workspaces,
                                          std::vector<int64_t> &block_dims, ResLimit *res_limit = nullptr);
std::string GetTilingDataRepr(const AutofuseTilingData *tiling_data);
extern "C" int64_t GetTilingKeyCount();

class E2EBackendInductorTopnCode : public testing::Test {
};

TEST_F(E2EBackendInductorTopnCode, GenerateTopnSolutionsTopnGreaterThanOneReturnsAlignedDistinctCandidates) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  const std::vector<std::map<std::string, std::string>> input_configs;
  std::vector<AutofuseTilingData> tiling_datas;
  std::vector<int64_t> workspaces;
  std::vector<int64_t> block_dims;

  EXPECT_GE(GetTilingKeyCount(), 1);
  constexpr int64_t topn = 4;
  EXPECT_EQ(GenerateTopnSolutions(32, 16, 16, input_configs, topn, tiling_datas, workspaces, block_dims, &res_limit), 0);
  ASSERT_GE(tiling_datas.size(), 1U);
  ASSERT_LE(static_cast<int64_t>(tiling_datas.size()), topn);
  ASSERT_EQ(tiling_datas.size(), workspaces.size());
  ASSERT_EQ(tiling_datas.size(), block_dims.size());

  const std::string default_repr = GetTilingDataRepr(&tiling_datas[0]);
  EXPECT_FALSE(default_repr.empty());
  EXPECT_NE(default_repr.find("AutofuseTilingData{"), std::string::npos);
  EXPECT_GT(block_dims[0], 0);
  EXPECT_GE(workspaces[0], 0);
  for (size_t i = 1; i < tiling_datas.size(); ++i) {
    const std::string repr = GetTilingDataRepr(&tiling_datas[i]);
    EXPECT_FALSE(repr.empty());
    EXPECT_NE(repr.find("AutofuseTilingData{"), std::string::npos);
    EXPECT_NE(repr, default_repr);
    EXPECT_GT(block_dims[i], 0);
    EXPECT_GE(workspaces[i], 0);
  }
}
