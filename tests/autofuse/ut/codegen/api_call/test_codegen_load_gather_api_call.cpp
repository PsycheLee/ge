#include "gtest/gtest.h"

#include "node_utils_ex.h"
#include "graph_utils.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common_utils.h"
#include "api_call_factory.h"
#include "gather_api_call.h"

using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

template<ge::DataType T>
void CreateGraph(ge::AscGraph &graph, int axis = 0) {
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
  gather.ir_attr.SetAxis(axis);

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

TEST(CodegenKernel, LoadGatherApiCall_ShouldReturnSuccess_WhenInputsAreNormal) {
  std::string binaryname = "GatherExtend";
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  ge::AscGraph graph("test");
  CreateGraph<ge::DT_FLOAT>(graph);
  auto node = graph.FindNode("gather");
  tpipe.AddTensor(node->inputs[0]);
  tpipe.AddTensor(node->inputs[1]);
  tpipe.AddTensor(node->outputs[0]);
  codegen::ApiTensor x1;
  codegen::ApiTensor x2;
  x1.id = node->inputs[0].attr.mem.tensor_id;
  x2.id = node->inputs[1].attr.mem.tensor_id;

  codegen::GatherApiCall call("GatherExtend");
  EXPECT_EQ(call.Init(node), 0);

  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
      "GatherExtend(global_-1, global_-1, global_-1[0], 4000, global_-1_actual_size, tmp_buf);\n"
  });
}

TEST(CodegenKernel, LoadGatherApiCall_ShouldReturnSuccess_WhenX1AxisHasMoreThanOneAxis) {
  std::string binaryname = "GatherExtend";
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

  tpipe.AddTensor(node->inputs[0]);
  tpipe.AddTensor(node->inputs[1]);
  tpipe.AddTensor(node->outputs[0]);
  codegen::ApiTensor x1;
  codegen::ApiTensor x2;
  x1.id = node->inputs[0].attr.mem.tensor_id;
  x2.id = node->inputs[1].attr.mem.tensor_id;

  codegen::GatherApiCall call("GatherExtend");
  EXPECT_EQ(call.Init(node), 0);

  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
      "GatherExtend(global_-1, global_-1[z3 * 4000], global_-1[0], "
      "4000, global_-1_actual_size, tmp_buf);\n"
  });
}

TEST(CodegenKernel, LoadGatherApiCall_ShouldReturnFalse_WhenAttrAxisIsNotLastAxis) {
  std::string binaryname = "GatherExtend";

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);

  ge::AscGraph graph("test");

  CreateGraph<ge::DT_FLOAT>(graph, 1);
  auto node = graph.FindNode("gather");
  tpipe.AddTensor(node->inputs[0]);
  tpipe.AddTensor(node->inputs[1]);
  tpipe.AddTensor(node->outputs[0]);
  codegen::ApiTensor x1;
  codegen::ApiTensor x2;
  x1.id = node->inputs[0].attr.mem.tensor_id;
  x2.id = node->inputs[1].attr.mem.tensor_id;

  codegen::GatherApiCall call("GatherExtend");
  EXPECT_EQ(call.Init(node), 0);

  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  auto status = call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(status, ge::FAILED);
}
