#include <iostream>
#include "gtest/gtest.h"
#include "check_input/stub_node.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "gen_model_info/stub_graph.h"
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

TEST_F(CheckContextST, ConstructCtx) {
  std::vector<ge::GeShape> input_shapes = {ge::GeShape({1}), ge::GeShape({1})};
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_INT32, ge::DT_INT32};

  gert::KernelContextHolder tiling_context_holder;
  bool ret = GetContextHolder(tiling_context_holder, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  auto input_tensor1 = tiling_context->GetInputTensor(1);
  EXPECT_NE(input_tensor1, nullptr);
  EXPECT_EQ(input_tensor1->GetDataType(), ge::DT_INT32);
  EXPECT_EQ(input_tensor1->GetStorageShape().GetDim(0), 1);
  EXPECT_EQ(input_tensor1->GetStorageFormat(), ge::FORMAT_ND);
}

TEST_F(CheckContextST, CheckVarsNum) {
  bool ret;
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats;
  std::vector<ge::DataType> input_datatypes;

  gert::KernelContextHolder tiling_context_holder1;
  input_shapes = {ge::GeShape({1})};
  input_formats = {ge::FORMAT_ND};
  input_datatypes = {ge::DT_INT32};
  ret = GetContextHolder(tiling_context_holder1, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingVarsNumCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_shapes = {ge::GeShape({1}), ge::GeShape({1})};
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  input_datatypes = {ge::DT_INT32, ge::DT_INT32};
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingVarsNumCheck0(tiling_context2));
}

TEST_F(CheckContextST, CheckDtype) {
  bool ret;
  std::vector<ge::GeShape> input_shapes = {ge::GeShape({1}), ge::GeShape({1})};
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes;

  gert::KernelContextHolder tiling_context_holder1;
  input_datatypes = {ge::DT_INT32, ge::DT_INT32};
  ret = GetContextHolder(tiling_context_holder1, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingVarsDtypeCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingVarsDtypeCheck0(tiling_context2));
}

TEST_F(CheckContextST, CheckFormat) {
  bool ret;
  std::vector<ge::GeShape> input_shapes = {ge::GeShape({1}), ge::GeShape({1})};
  std::vector<ge::Format> input_formats;
  std::vector<ge::DataType> input_datatypes = {ge::DT_INT32, ge::DT_INT32};

  gert::KernelContextHolder tiling_context_holder1;
  input_formats = {ge::FORMAT_NCHW, ge::FORMAT_ND};
  ret = GetContextHolder(tiling_context_holder1, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingVarsFormatCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingVarsFormatCheck0(tiling_context2));
}

TEST_F(CheckContextST, CheckDim) {
  bool ret;
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_INT32, ge::DT_INT32};

  gert::KernelContextHolder tiling_context_holder1;
  input_shapes = {ge::GeShape({2,3,4,5,6,7}), ge::GeShape({2,3,4,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder1, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingVarsShapeDimCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_shapes = {ge::GeShape({2,3,4,5,6,7,8}), ge::GeShape({2,3,4,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingVarsShapeDimCheck0(tiling_context2));
}

TEST_F(CheckContextST, CheckShape) {
  bool ret;
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_INT32, ge::DT_INT32};

  gert::KernelContextHolder tiling_context_holder1;
  input_shapes = {ge::GeShape({2,3,4,5,6,7,5}), ge::GeShape({2,3,4,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder1, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingVarsShapeCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_shapes = {ge::GeShape({2,3,4,5,6,7,8}), ge::GeShape({2,3,4,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingVarsShapeCheck0(tiling_context2));
  
  gert::KernelContextHolder tiling_context_holder3;
  input_shapes = {ge::GeShape({2,3,4,5,6,7,8}), ge::GeShape({1,2,6,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder3, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context3 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder3.context_);
  EXPECT_TRUE(TilingVarsShapeCheck0(tiling_context3));
}

TEST_F(CheckContextST, CheckInputVars) {
  bool ret;
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};

  gert::KernelContextHolder tiling_context_holder1;
  input_shapes = {ge::GeShape({2,3}), ge::GeShape({5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder1, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context1 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder1.context_);
  EXPECT_FALSE(TilingInputVarsCheck0(tiling_context1));

  gert::KernelContextHolder tiling_context_holder2;
  input_shapes = {ge::GeShape({2,3,4,5,6,10,8}), ge::GeShape({2,3,4,5,6,7,8})};
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(TilingInputVarsCheck0(tiling_context2));
}

TEST_F(CheckContextST, CheckSetAxis) {
  bool ret;
  
  std::vector<ge::GeShape> input_shapes = {ge::GeShape({11,1,2,3,4,5,6}), ge::GeShape({11,1,2,3,4,10,6})};
  std::vector<ge::Format> input_formats = {ge::FORMAT_ND, ge::FORMAT_ND};
  std::vector<ge::DataType> input_datatypes = {ge::DT_FLOAT16, ge::DT_FLOAT16};
  TilingData tiling_data;
  gert::KernelContextHolder tiling_context_holder2;
  ret = GetContextHolder(tiling_context_holder2, input_shapes, input_formats, input_datatypes);
  EXPECT_TRUE(ret);
  auto tiling_context2 = reinterpret_cast<gert::TilingContext *>(tiling_context_holder2.context_);
  EXPECT_TRUE(SetAxisSize0(tiling_data, tiling_context2));

  EXPECT_EQ(tiling_data.get_B(), 2);
  EXPECT_EQ(tiling_data.get_D(), 6);
  EXPECT_EQ(tiling_data.get_G(), 4);
  EXPECT_EQ(tiling_data.get_N(), 3);
  EXPECT_EQ(tiling_data.get_S1(), 5);
  EXPECT_EQ(tiling_data.get_S2(), 10);
}