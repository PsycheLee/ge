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

class E2EInductorTopnMultiGroup : public testing::Test {
};

TEST_F(E2EInductorTopnMultiGroup, MultiGroupReprAndDefaultAnchor) {
  ResLimit res_limit = {1, 48, 0, 192 * 1024, {0}};
  const std::vector<std::map<std::string, std::string>> input_configs;
  std::vector<AutofuseTilingData> tiling_datas;
  std::vector<int64_t> workspaces;
  std::vector<int64_t> block_dims;

  EXPECT_EQ(GenerateTopnSolutions(32, input_configs, 4, tiling_datas, workspaces, block_dims, &res_limit), 0);
  ASSERT_FALSE(tiling_datas.empty());
  ASSERT_EQ(tiling_datas.size(), workspaces.size());
  ASSERT_EQ(tiling_datas.size(), block_dims.size());

  const std::string default_repr = GetTilingDataRepr(&tiling_datas[0]);
  EXPECT_FALSE(default_repr.empty());
  EXPECT_NE(default_repr.find("graph0"), std::string::npos);
  EXPECT_NE(default_repr.find("tiling_data = {"), std::string::npos);

  if (tiling_datas.size() > 1U) {
    EXPECT_NE(GetTilingDataRepr(&tiling_datas[1]), default_repr);
  }
}
