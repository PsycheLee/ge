#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"

using namespace ge::ops;
using namespace codegen;
using namespace ge::ascir_op;
using namespace testing;

extern Status DichotomyReduceApicall(std::string api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                               const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                               const ApiAttr &api_attr, std::string &result);

class ReduceSumApiTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(ReduceSumApiTest, ReduceSumApiTest_InvalidApiName) {
  std::string binaryname = "test_binary";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  std::string result;

  ge::SizeVar s0(ge::Symbol("s0"));
  ge::SizeVar s1(ge::Symbol("s1"));
  ge::SizeVar s2(ge::Symbol("s2"));
  ge::Expression Two = ge::Symbol(2);
  ge::Expression Four = ge::Symbol(4);
  ge::Axis z0{.id = 0, .name = "z0", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s0.expr};
  ge::Axis z1{.id = 1, .name = "z1", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s1.expr};
  ge::Axis z2{.id = 2, .name = "z2", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s2.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);

  codegen::TPipe tpipe("tpipe", tiler);
  ge::AscGraph graph("test");
  ge::ascir_op::Data x("x", graph);
  auto node = graph.FindNode("x");
  ge::AscTensor tensor = node->outputs[0];

  tensor.attr.axis = {z0.id, z1.id, z2.id};
  tensor.attr.vectorized_axis = {z0.id, z1.id, z2.id};
  tensor.attr.repeats = {z0.size, z1.size, z2.size};
  tensor.attr.strides = {z1.size * z2.size * Four, z2.size * Two, One};
  tensor.attr.mem.tensor_id = 1;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  tensor.attr.mem.position = ge::Position::kPositionVecIn;
  tensor.attr.opt.merge_scope = ge::kIdNone;
  tensor.attr.buf.id = 2;
  vector<ge::Expression> vectorized_strides{One, One, Zero};
  vectorized_strides[0] = z1.size;
  tensor.attr.vectorized_strides = vectorized_strides;

  std::string dtype_name;
  Tensor::DtypeName(tensor.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensor, dtype_name);
  tensor1.is_constant = true;
  inputs.push_back(std::ref(tensor1));

  // Setup outputs
  Tensor output_tensor(tensor, dtype_name);
  outputs.push_back(std::ref(output_tensor));

  // Call the function
  Status status = DichotomyReduceApicall("Max", tpipe, current_axis, inputs, outputs, api_attr, result);

  // Check the result
  EXPECT_EQ(status, ge::FAILED);
}

TEST_F(ReduceSumApiTest, ReduceSumApiTest_ARPatternNonNumericReduce) {
  std::string binaryname = "Sum";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  std::string result;

  ge::SizeVar s0(ge::Symbol("s0"));
  ge::SizeVar s1(ge::Symbol("s1"));
  ge::Expression Two = ge::Symbol(2);
  ge::Expression Four = ge::Symbol(4);
  ge::Axis z0{.id = 0, .name = "z0", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s0.expr};
  ge::Axis z1{.id = 1, .name = "z1", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s1.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);

  codegen::TPipe tpipe("tpipe", tiler);
  ge::AscGraph graph("test");
  ge::ascir_op::Data x("x", graph);
  auto node = graph.FindNode("x");
  ge::AscTensor tensor = node->outputs[0];

  tensor.attr.axis = {z0.id, z1.id};
  tensor.attr.vectorized_axis = {z0.id, z1.id};
  tensor.attr.repeats = {z0.size, z1.size};
  tensor.attr.strides = {z1.size, One};
  tensor.attr.mem.tensor_id = 1;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  tensor.attr.mem.position = ge::Position::kPositionVecIn;
  tensor.attr.opt.merge_scope = ge::kIdNone;
  tensor.attr.buf.id = 2;
  vector<ge::Expression> vectorized_strides{One, Zero};
  tensor.attr.vectorized_strides = vectorized_strides;

  std::string dtype_name;
  Tensor::DtypeName(tensor.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensor, dtype_name);
  tensor1.is_constant = true;
  inputs.push_back(std::ref(tensor1));

  // Setup outputs
  Tensor output_tensor(tensor, dtype_name);
  outputs.push_back(std::ref(output_tensor));
  api_attr.isNumericReduce = false;
  // Call the function
  Status status = DichotomyReduceApicall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);

  // Check the result
  EXPECT_EQ(status, ge::SUCCESS);
}

TEST_F(ReduceSumApiTest, ReduceSumApiTest_RAPatternNonNumericReduce) {
  std::string binaryname = "Sum";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  std::string result;

  ge::SizeVar s0(ge::Symbol("s0"));
  ge::SizeVar s1(ge::Symbol("s1"));
  ge::Expression Two = ge::Symbol(2);
  ge::Expression Four = ge::Symbol(4);
  ge::Axis z0{.id = 0, .name = "z0", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s0.expr};
  ge::Axis z1{.id = 1, .name = "z1", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s1.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);

  codegen::TPipe tpipe("tpipe", tiler);
  ge::AscGraph graph("test");
  ge::ascir_op::Data x("x", graph);
  auto node = graph.FindNode("x");
  ge::AscTensor tensor = node->outputs[0];

  tensor.attr.axis = {z0.id, z1.id};
  tensor.attr.vectorized_axis = {z0.id, z1.id};
  tensor.attr.repeats = {z0.size, z1.size};
  tensor.attr.strides = {z1.size, One};
  tensor.attr.mem.tensor_id = 1;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  tensor.attr.mem.position = ge::Position::kPositionVecIn;
  tensor.attr.opt.merge_scope = ge::kIdNone;
  tensor.attr.buf.id = 2;
  vector<ge::Expression> vectorized_strides{Zero, One};
  tensor.attr.vectorized_strides = vectorized_strides;

  std::string dtype_name;
  Tensor::DtypeName(tensor.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensor, dtype_name);
  tensor1.is_constant = true;
  inputs.push_back(std::ref(tensor1));

  // Setup outputs
  Tensor output_tensor(tensor, dtype_name);
  outputs.push_back(std::ref(output_tensor));
  api_attr.isNumericReduce = false;
  // Call the function
  Status status = DichotomyReduceApicall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);

  // Check the result
  EXPECT_EQ(status, ge::SUCCESS);
}

TEST_F(ReduceSumApiTest, ReduceSumApiTest_ARPatternNumericReduce) {
  std::string binaryname = "Sum";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  std::string result;

  ge::SizeVar s0(ge::Symbol("s0"));
  ge::SizeVar s1(ge::Symbol("s1"));
  ge::Expression Two = ge::Symbol(2);
  ge::Expression Four = ge::Symbol(4);
  ge::Axis z0{.id = 0, .name = "z0", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s0.expr};
  ge::Axis z1{.id = 1, .name = "z1", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s1.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);

  codegen::TPipe tpipe("tpipe", tiler);
  ge::AscGraph graph("test");
  ge::ascir_op::Data x("x", graph);
  auto node = graph.FindNode("x");
  ge::AscTensor tensor = node->outputs[0];

  tensor.attr.axis = {z0.id, z1.id};
  tensor.attr.vectorized_axis = {z0.id, z1.id};
  tensor.attr.repeats = {z0.size, z1.size};
  tensor.attr.strides = {z1.size, One};
  tensor.attr.mem.tensor_id = 1;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  tensor.attr.mem.position = ge::Position::kPositionVecIn;
  tensor.attr.opt.merge_scope = ge::kIdNone;
  tensor.attr.buf.id = 2;
  vector<ge::Expression> vectorized_strides{One, Zero};
  tensor.attr.vectorized_strides = vectorized_strides;

  std::string dtype_name;
  Tensor::DtypeName(tensor.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensor, dtype_name);
  tensor1.is_constant = true;
  inputs.push_back(std::ref(tensor1));

  // Setup outputs
  Tensor output_tensor(tensor, dtype_name);
  outputs.push_back(std::ref(output_tensor));
  api_attr.isNumericReduce = true;
  // Call the function
  Status status = DichotomyReduceApicall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);

  // Check the result
  EXPECT_EQ(status, ge::SUCCESS);
}

TEST_F(ReduceSumApiTest, ReduceSumApiTest_RAPatternNumericReduce) {
  std::string binaryname = "Sum";

  std::vector<ascir::AxisId> current_axis;
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  ApiAttr api_attr;
  std::string result;

  ge::SizeVar s0(ge::Symbol("s0"));
  ge::SizeVar s1(ge::Symbol("s1"));
  ge::Expression Two = ge::Symbol(2);
  ge::Expression Four = ge::Symbol(4);
  ge::Axis z0{.id = 0, .name = "z0", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s0.expr};
  ge::Axis z1{.id = 1, .name = "z1", .type = ge::Axis::Type::kAxisTypeOriginal, .size = s1.expr};

  codegen::Tiler tiler;
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddAxis(z0);
  tiler.AddAxis(z1);

  codegen::TPipe tpipe("tpipe", tiler);
  ge::AscGraph graph("test");
  ge::ascir_op::Data x("x", graph);
  auto node = graph.FindNode("x");
  ge::AscTensor tensor = node->outputs[0];

  tensor.attr.axis = {z0.id, z1.id};
  tensor.attr.vectorized_axis = {z0.id, z1.id};
  tensor.attr.repeats = {z0.size, z1.size};
  tensor.attr.strides = {z1.size, One};
  tensor.attr.mem.tensor_id = 1;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  tensor.attr.mem.position = ge::Position::kPositionVecIn;
  tensor.attr.opt.merge_scope = ge::kIdNone;
  tensor.attr.buf.id = 2;
  vector<ge::Expression> vectorized_strides{Zero, One};
  tensor.attr.vectorized_strides = vectorized_strides;

  std::string dtype_name;
  Tensor::DtypeName(tensor.attr.dtype, dtype_name);
  // Setup inputs
  Tensor tensor1(tensor, dtype_name);
  tensor1.is_constant = true;
  inputs.push_back(std::ref(tensor1));

  // Setup outputs
  Tensor output_tensor(tensor, dtype_name);
  outputs.push_back(std::ref(output_tensor));
  api_attr.isNumericReduce = true;
  // Call the function
  Status status = DichotomyReduceApicall(binaryname, tpipe, current_axis, inputs, outputs, api_attr, result);

  // Check the result
  EXPECT_EQ(status, ge::SUCCESS);
}
