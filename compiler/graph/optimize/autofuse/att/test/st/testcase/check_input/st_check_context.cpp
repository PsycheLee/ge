#include <iostream>
#include "gtest/gtest.h"
#include "check_input/stub_node.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_context_builder.h"
#include "exe_graph/runtime/device_tiling_context_builder.h"
#include "platform/platform_infos_def.h"
#include "check_input/src/context_func.cpp"

class CheckContextST : public ::testing::Test {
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

TEST_F(CheckContextST, CheckPreTiling) {
  bool ret;
  uint64_t head_num_val = 10;
  gert::KernelContextHolder tiling_context_holder;
  std::vector<ge::GeShape> input_shapes = {ge::GeShape({1})};
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_INT32};
  
  ret = GetContextHolder(tiling_context_holder, head_num_val, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  TilingData tiling_data;
  PreTiling(tiling_data, tiling_context);
  EXPECT_EQ(tiling_data.get_block_dim(), 48u);
  EXPECT_EQ(tiling_data.get_hbm_size(), 10 * 1024 * 1024);
  EXPECT_EQ(tiling_data.get_ub_size(), 192 * 1024);
}

TEST_F(CheckContextST, CheckInputVars) {
  bool ret;
  uint64_t head_num_val = 10;
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};

  gert::KernelContextHolder tiling_context_holder1;
  input_shapes = {ge::GeShape({2,3}), ge::GeShape({5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder1, head_num_val, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingInputVarsCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_shapes = {ge::GeShape({2,3,4,5,6,10,8}), ge::GeShape({2,3,4,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder2, head_num_val, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingInputVarsCheck0(tiling_context2));
}

TEST_F(CheckContextST, TestCheckandSet) {
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats;
  std::vector<ge::DataType> input_datatypes;
  gert::TilingContext *tiling_context;
  TilingData tiling_data;

  input_shapes = {ge::GeShape({1}), ge::GeShape({1})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_INT32, ge::DT_INT32};
  gert::KernelContextHolder tiling_context_holder;
  GetContextHolder(tiling_context_holder, 2, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_FALSE(CheckandSetInput(tiling_data, tiling_context, 0u));

  input_shapes = {ge::GeShape({11,1,2,3,4,5,6}), ge::GeShape({11,1,2,3,4,10,6})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_NCHW};
  input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  GetContextHolder(tiling_context_holder, 2, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_FALSE(CheckandSetInput(tiling_data, tiling_context, 0u));

  input_shapes = {ge::GeShape({11,1,2,3,4,5,6}), ge::GeShape({11,1,2,3,4,10,6})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_FLOAT16, ge::DT_INT32};
  GetContextHolder(tiling_context_holder, 2, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_FALSE(CheckandSetInput(tiling_data, tiling_context, 0u));

  input_shapes = {ge::GeShape({11,1,2,3,4,5,6}), ge::GeShape({11,1,2,3,4,10,6})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  GetContextHolder(tiling_context_holder, 11, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_FALSE(CheckandSetInput(tiling_data, tiling_context, 0u));

  input_shapes = {ge::GeShape({11,1,3,3,4,5,6}), ge::GeShape({11,1,2,3,4,10,6})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  GetContextHolder(tiling_context_holder, 2, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_FALSE(CheckandSetInput(tiling_data, tiling_context, 0u));

  input_shapes = {ge::GeShape({11,99999999999,2,3,4,5,6}), ge::GeShape({11,99999999999,2,3,4,10,6})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  GetContextHolder(tiling_context_holder, 2, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_FALSE(CheckandSetInput(tiling_data, tiling_context, 0u));

  input_shapes = {ge::GeShape({11,1,2,3,4,5,6}), ge::GeShape({11,1,2,3,4,10,6})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  GetContextHolder(tiling_context_holder, 2, input_shapes, input_formats, input_datatypes);
  tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  EXPECT_TRUE(CheckandSetInput(tiling_data, tiling_context, 0u));
  EXPECT_EQ(tiling_data.get_B(), 2);
  EXPECT_EQ(tiling_data.get_D(), 6);
  EXPECT_EQ(tiling_data.get_G(), 4);
  EXPECT_EQ(tiling_data.get_N(), 3);
  EXPECT_EQ(tiling_data.get_S1(), 5);
  EXPECT_EQ(tiling_data.get_S2(), 10);
}

