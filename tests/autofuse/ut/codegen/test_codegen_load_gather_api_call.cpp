#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"

#include "graph/operator_reg.h"
#include "graph_utils_ex.h"
#include "node_utils.h"
#include "op_desc_utils.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"


using namespace ge::ops;
using namespace codegen;
using namespace ge::ascir_op;
using namespace testing;

extern Status LoadGatherApiCall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                                std::string &result);

class LoadGatherApiCallTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

template<ge::DataType T>
void CreateGraph(ge::AscGraph &graph) {
  ge::Expression One = ge::Symbol(1);
  ge::Expression param_last_exp = ge::Symbol(4000);
  ge::Expression indices_first_exp = ge::Symbol(100);
  ge::Expression indices_second_exp = ge::Symbol(100);

  auto z0 = graph.CreateAxis("z0", param_last_exp);
  auto z1 = graph.CreateAxis("z1", indices_first_exp);
  auto z2 = graph.CreateAxis("z2", indices_second_exp);

  ge::ascir_op::Data x1("x1", graph);
  ge::ascir_op::Data x2("x2", graph);
  ge::ascir_op::Gather gather("gather");
  ge::ascir_op::Store store("store");
  ge::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id};
  *x1.y.repeats = {param_last_exp};
  *x1.y.strides = {One};

  x2.attr.sched.axis = {z1.id, z2.id};
  x2.y.dtype = ge::DT_INT64;
  *x2.y.axis = {z1.id, z2.id};
  *x2.y.repeats = {indices_first_exp, indices_second_exp};
  *x2.y.strides = {indices_second_exp, One};

  gather.x1 = x1.y;
  gather.x2 = x2.y;
  gather.attr.sched.axis = {z1.id, z2.id};
  gather.y.dtype = T;
  *gather.y.axis = {z1.id, z2.id};
  *gather.y.repeats = {indices_first_exp, indices_second_exp};
  *gather.y.strides = {indices_second_exp, One};
  gather.ir_attr.SetAxis(0);

  store.x = gather.y;
  store.attr.sched.axis = {z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z1.id, z2.id};
  *store.y.repeats = {indices_first_exp, indices_second_exp};
  *store.y.strides = {indices_second_exp, One};

  y.x = store.y;
  y.attr.sched.axis = {z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z1.id, z2.id};
  *y.y.repeats = {indices_first_exp, indices_second_exp};
  *y.y.strides = {indices_second_exp, One};
}

template<ge::DataType T>
void CreateManyAxisGraph(ge::AscGraph &graph, std::vector<ge::Axis> &axes, std::vector<ge::Expression> &exps) {
  ge::ascir_op::Data x1("x1", graph);
  ge::ascir_op::Data x2("x2", graph);
  ge::ascir_op::Gather gather("gather");
  ge::ascir_op::Store store("store");
  ge::ascir_op::Output y("y");

  x1.attr.sched.axis = {axes[0].id, axes[1].id};
  x1.y.dtype = T;
  *x1.y.axis = {axes[0].id, axes[1].id};
  *x1.y.repeats = {exps[0], exps[1]};
  *x1.y.strides = {exps[1], exps[4]};

  x2.attr.sched.axis = {axes[2].id, axes[3].id};
  x2.y.dtype = ge::DT_INT64;
  *x2.y.axis = {axes[2].id, axes[3].id};
  *x2.y.repeats = {exps[2], exps[3]};
  *x2.y.strides = {exps[3], exps[4]};

  gather.x1 = x1.y;
  gather.x2 = x2.y;
  gather.attr.sched.axis = {axes[2].id, axes[3].id};
  gather.y.dtype = T;
  *gather.y.axis = {axes[2].id, axes[3].id};
  *gather.y.repeats = {exps[2], exps[3]};
  *gather.y.strides = {exps[3], exps[4]};
  gather.ir_attr.SetAxis(1);

  store.x = gather.y;
  store.attr.sched.axis = {axes[2].id, axes[3].id};
  store.y.dtype = T;
  *store.y.axis = {axes[2].id, axes[3].id};
  *store.y.repeats = {exps[2], exps[3]};
  *store.y.strides = {exps[3], exps[4]};

  y.x = store.y;
  y.attr.sched.axis = {axes[2].id, axes[3].id};
  y.y.dtype = T;
  *y.y.axis = {axes[2].id, axes[3].id};
  *y.y.repeats = {exps[2], exps[3]};
  *y.y.strides = {exps[3], exps[4]};
}

/**
 * @tc.name  : LoadGatherApiCall_ShouldReturnSuccess_WhenInputsAreNormal
 * @tc.number: LoadGatherApiCall_001
 * @tc.desc  : Test scenario where all inputs are constant
 */
TEST_F(LoadGatherApiCallTest, LoadGatherApiCall_ShouldReturnSuccess_WhenInputsAreNormal) {
  std::string binaryname = "GatherExtend";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  std::string result;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);

  ge::AscGraph graph("test");

  CreateGraph<ge::DT_FLOAT>(graph);
  auto node = graph.FindNode("gather");
  ge::AscTensor asc_tensor1 = node->inputs[0];
  ge::AscTensor asc_tensor2 = node->inputs[1];
  ge::AscTensor asc_tensor3 = node->outputs[0];


  std::string dtype_name;
  Tensor::DtypeName(asc_tensor1.attr.dtype, dtype_name);
  Tensor tensor1(asc_tensor1, dtype_name);
  Tensor tensor2(asc_tensor2, dtype_name);
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));

  Tensor output_tensor(asc_tensor3, dtype_name);;
  outputs.push_back(std::ref(output_tensor));

  Status status = LoadGatherApiCall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);
  EXPECT_EQ(status, ge::SUCCESS);
  EXPECT_EQ(result, "GatherExtend(global_-1, global_-1[0], global_-1[0], 4000, global_-1_actual_size, tmp_buf);\n");
}

/**
 * @tc.name  : LoadGatherApiCall_ShouldReturnSuccess_WhenX1AxisHasMoreThanOneAxis
 * @tc.number: LoadGatherApiCall_001
 * @tc.desc  : Test scenario where x1 has more than one axis
 */
TEST_F(LoadGatherApiCallTest, LoadGatherApiCall_ShouldReturnSuccess_WhenX1AxisHasMoreThanOneAxis) {
  std::string binaryname = "GatherExtend";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  api_attr.gather_axis = 1;
  std::string result;

  ge::AscGraph graph("test");
  codegen::Tiler tiler;

  ge::Expression One = ge::Symbol(1);
  ge::Expression param_first_exp = ge::Symbol(8);
  ge::Expression param_last_exp = ge::Symbol(4000);
  ge::Expression indices_first_exp = ge::Symbol(100);
  ge::Expression indices_second_exp = ge::Symbol(100);

  auto z0 = graph.CreateAxis("z0", param_first_exp);
  auto z1 = graph.CreateAxis("z1", param_last_exp);
  auto z2 = graph.CreateAxis("z2", indices_first_exp);
  auto z3 = graph.CreateAxis("z3", indices_second_exp);
  auto z0z1 = graph.CreateAxis("z0z1", param_first_exp * param_last_exp);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddAxis(z0z1);

  codegen::TPipe tpipe("tpipe", tiler);
  std::vector<ge::Axis> axes{z0, z1, z2, z3};
  std::vector<ge::Expression> exps{param_first_exp, param_last_exp, indices_first_exp, indices_second_exp, One};

  CreateManyAxisGraph<ge::DT_FLOAT>(graph, axes, exps);
  auto node = graph.FindNode("gather");
  ge::AscTensor asc_tensor1 = node->inputs[0];
  ge::AscTensor asc_tensor2 = node->inputs[1];
  ge::AscTensor asc_tensor3 = node->outputs[0];


  std::string dtype_name;
  Tensor::DtypeName(asc_tensor1.attr.dtype, dtype_name);
  Tensor tensor1(asc_tensor1, dtype_name);
  Tensor tensor2(asc_tensor2, dtype_name);
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));

  Tensor output_tensor(asc_tensor3, dtype_name);;
  outputs.push_back(std::ref(output_tensor));

  Status status = LoadGatherApiCall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);
  EXPECT_EQ(status, ge::SUCCESS);
  EXPECT_EQ(result, "GatherExtend(global_-1, global_-1[z0z1 * 4000], global_-1[0], "
            "4000, global_-1_actual_size, tmp_buf);\n");
}

/**
 * @tc.name  : LoadGatherApiCall_ShouldReturnFalse_WhenAttrAxisIsNotLastAxis
 * @tc.number: LoadGatherApiCall_001
 * @tc.desc  : Test scenario where all inputs are constant
 */
TEST_F(LoadGatherApiCallTest, LoadGatherApiCall_ShouldReturnFalse_WhenAttrAxisIsNotLastAxis) {
  std::string binaryname = "GatherExtend";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  api_attr.gather_axis = 1;
  std::string result;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);

  ge::AscGraph graph("test");

  CreateGraph<ge::DT_FLOAT>(graph);
  auto node = graph.FindNode("gather");
  ge::AscTensor asc_tensor1 = node->inputs[0];
  ge::AscTensor asc_tensor2 = node->inputs[1];
  ge::AscTensor asc_tensor3 = node->outputs[0];


  std::string dtype_name;
  Tensor::DtypeName(asc_tensor1.attr.dtype, dtype_name);
  Tensor tensor1(asc_tensor1, dtype_name);
  Tensor tensor2(asc_tensor2, dtype_name);
  inputs.push_back(std::ref(tensor1));
  inputs.push_back(std::ref(tensor2));

  Tensor output_tensor(asc_tensor3, dtype_name);
  outputs.push_back(std::ref(output_tensor));

  Status status = LoadGatherApiCall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);
  EXPECT_EQ(status, ge::FAILED);
}

/**
 * @tc.name  : ApiCallParseAttr_ShouldReturnSuccess_WhenAttrSet
 * @tc.number: LoadGatherApiCall_004
 * @tc.desc  : Test scenario where all inputs are normal
 */
TEST_F(LoadGatherApiCallTest, ApiCallParseAttr_ShouldReturnSuccess_WhenAttrSet) {
  ge::AscGraph graph("test");
  CreateGraph<ge::DT_FLOAT>(graph);
  auto node = graph.FindNode("gather");

  codegen::ApiCall call(node);
  Status status = call.ParseAttr(node);
  EXPECT_EQ(call.api_attr.gather_axis, 0);
  EXPECT_EQ(status, ge::SUCCESS);
}