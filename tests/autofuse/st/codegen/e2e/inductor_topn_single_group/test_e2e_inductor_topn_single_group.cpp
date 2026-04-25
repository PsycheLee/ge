#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "autofuse_tiling_data.h"

struct ResLimit {
  uint32_t valid_num = 0;
  uint32_t aiv_num = 0;
  uint32_t aic_num = 0;
  uint32_t ub_size = 0;
  uint32_t resv[10];
};

extern "C" int64_t GenerateTopnSolutions(int64_t s0,
                                          const std::vector<std::map<std::string, std::string>> &input_configs,
                                          int64_t topn,
                                          std::vector<AutofuseTilingData> &tiling_datas,
                                          std::vector<int64_t> &workspaces,
                                          std::vector<int64_t> &block_dims,
                                          ResLimit *res_limit = nullptr);
std::string GetTilingDataRepr(const AutofuseTilingData *tiling_data);

class E2EInductorTopnSingleGroup : public testing::Test {
};

TEST_F(E2EInductorTopnSingleGroup, SingleGroupTopnOneBasicClosure) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  const std::vector<std::map<std::string, std::string>> input_configs;
  std::vector<AutofuseTilingData> tiling_datas;
  std::vector<int64_t> workspaces;
  std::vector<int64_t> block_dims;

  EXPECT_EQ(GenerateTopnSolutions(32, input_configs, 1, tiling_datas, workspaces, block_dims, &res_limit), 0);
  ASSERT_EQ(tiling_datas.size(), 1U);
  ASSERT_EQ(tiling_datas.size(), workspaces.size());
  ASSERT_EQ(tiling_datas.size(), block_dims.size());

  const std::string repr = GetTilingDataRepr(&tiling_datas[0]);
  EXPECT_FALSE(repr.empty());
  EXPECT_NE(repr.find(".block_dim = "), std::string::npos);
  EXPECT_NE(repr.find(".corenum = "), std::string::npos);
  EXPECT_NE(repr.find(".ub_size = "), std::string::npos);
  EXPECT_NE(repr.find(".tiling_key = "), std::string::npos);
}
