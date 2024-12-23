#include "gtest/gtest.h"
#include "generator/extra_info_gen/extra_info_generator.h"

namespace att {
class CheckGenCheckUT : public ::testing::Test {
 public:
  static void SetUpTestCase() {
    std::cout << "Test begin." << std::endl;
  }
  static void TearDownTestCase() {
    std::cout << "Test end." << std::endl;
  }

  void SetUp() override {}

  void TearDown() override {}
};

TEST_F(CheckGenCheckUT, GetDimCheckCode) {
  std::map<uint32_t, uint32_t> max_dim;
  std::map<uint32_t, uint32_t> min_dim;
  std::map<uint32_t, std::vector<int64_t>> map_A;
  std::map<uint32_t, std::vector<int64_t>> map_B;
  std::map<std::string, std::map<uint32_t, std::vector<int64_t>>> axis_map;
  map_A[0] = {0, -2};
  map_A[1] = {0, -2};
  map_A[2] = {INT64_MAX};
  axis_map["A"] = map_A;
  
  map_B[0] = {-1, 4};
  map_B[1] = {1, -3};
  map_B[2] = {0, -3};
  axis_map["B"] = map_B;
  EXPECT_EQ(GenDimMap(axis_map, max_dim, min_dim), SUCCESS);
  EXPECT_FALSE(max_dim.size() == 0);
}
}