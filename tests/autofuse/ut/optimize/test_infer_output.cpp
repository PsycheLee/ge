#include "gtest/gtest.h"
#include "ascgraph_info_complete.h"
#include "ascir_ops.h"
#include "optimize.h"
#include "ascgraph_info_complete.h"

using namespace ge;

class TestInferOutput : public ::testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_DEBUG, 0);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
  optimize::Optimizer optimizer;

  TestInferOutput() : optimizer(optimize::OptimizerOptions{}) {}
};

TEST_F(TestInferOutput, LoadAndStore_WillUseInputDtype) {
  ge::AscGraph test_graph("test");

  ge::ascir_op::Data x("x", test_graph);
  x.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load("load");
  load.x = x.y;

  ge::ascir_op::Store store("store");
  store.x = load.y;

  //test_graph.SetInputs({x});
  optimize::AscGraphInfoComplete::InferOutput(test_graph);

  auto load_node = test_graph.FindNode("load");
  EXPECT_EQ(load_node->outputs[0].attr.dtype, ge::DT_FLOAT16);

  auto store_node = test_graph.FindNode("store");
  EXPECT_EQ(store_node->outputs[0].attr.dtype, ge::DT_FLOAT16);
}

TEST_F(TestInferOutput, ElemwiseUniary_WillUseInputDtypeAndStride) {
  ge::AscGraph test_graph("test");
  auto s2 = test_graph.CreateSizeVar("s2");
  auto s3 = test_graph.CreateSizeVar("s3");

  ge::ascir_op::Data x("x", test_graph);
  x.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load("load");
  load.x = x.y;
  *load.y.axis = {1};
  *load.y.repeats = {s2};
  *load.y.strides = {s3};

  ge::ascir_op::Abs abs("abs");
  abs.x = load.y;

  optimize::AscGraphInfoComplete::InferOutput(test_graph);

  auto abs_node = test_graph.FindNode("abs");
  EXPECT_EQ(abs_node->outputs[0].attr.dtype, ge::DT_FLOAT16);
  EXPECT_EQ(abs_node->outputs[0].attr.axis[0], 1);
  EXPECT_EQ(abs_node->outputs[0].attr.repeats[0], s2);
  EXPECT_EQ(abs_node->outputs[0].attr.strides[0], s3);
}
