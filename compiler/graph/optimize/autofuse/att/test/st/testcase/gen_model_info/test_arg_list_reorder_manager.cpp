#include <iostream>
#include "gtest/gtest.h"
#include "expr_gen/arg_list_reorder_manager.h"
#include "axes_priority_reg/axes_priority_reg.h"

namespace att{
class TestArgListReorderManager : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
     // Code here will be called immediately after the constructor (right
     // before each test).
  }

  void TearDown() override {
     // Code here will be called immediately after each test (right
     // before the destructor).
  }
};

TEST_F(TestArgListReorderManager, case0)
{
  //Define TuningSpace
  //Create node: MatMul
  //input : [m, k][k, n]
  //repeat : [M, K][K, N]
  //stride : [MM, KK][KK, NN]
  //output : [m, n, k]
  //repeat : [M, N, ONE]
  //stride : [MM, NN, ZERO]
  NodeInfo MatMul;
  Tensor Tensor00;
  std::shared_ptr<Tensor> tensor00 = std::make_shared<Tensor>(Tensor00);
  Tensor Tensor01;
  std::shared_ptr<Tensor> tensor01 = std::make_shared<Tensor>(Tensor01);
  Tensor Tensor02;
  std::shared_ptr<Tensor> tensor02 = std::make_shared<Tensor>(Tensor02);
  SubAxis subaxis_m;
  auto m = std::make_unique<SubAxis>(subaxis_m);
  SubAxis subaxis_k;
  auto k = std::make_unique<SubAxis>(subaxis_k);
  SubAxis subaxis_n;
  auto n = std::make_unique<SubAxis>(subaxis_n);
  auto M = ge::expression::Expression::CreateExpression("M");
  auto K = ge::expression::Expression::CreateExpression("K");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto MM = ge::expression::Expression::CreateExpression("MM");
  auto KK = ge::expression::Expression::CreateExpression("KK");
  auto NN = ge::expression::Expression::CreateExpression("NN");
  auto ONE = ge::expression::Expression::CreateExpression(1, "ONE");
  auto ZERO = ge::expression::Expression::CreateExpression(0, "ZERO");
  m->name = "m";
  k->name = "k";
  n->name = "n";
  tensor00->name = "MatMul_input_0";
  tensor00->dim_info = {m.get(), k.get()};
  tensor00->repeat = {M, K};
  tensor00->stride = {MM, KK};
  tensor01->name = "MatMul_input_1";
  tensor01->dim_info = {k.get(), n.get()};
  tensor01->repeat = {K, N};
  tensor01->stride = {KK, NN};
  tensor02->name = "MatMul_output_0";
  tensor02->dim_info = {m.get(), n.get(), k.get()};
  tensor02->repeat = {M, N, ONE};
  tensor02->stride = {MM, NN, ZERO};
  MatMul.name = "MatMul";
  MatMul.node_type = "MatMul";
  MatMul.inputs = {tensor00, tensor01};
  MatMul.outputs = {tensor02};

  //Create node: Load
  //input : [a, b]
  //repeat : [A, B]
  //stride : [AA, BB]
  //output : [a, b]
  //repeat : [A, B]
  //stride : [AA, BB]
  NodeInfo Load;
  Tensor Tensor10;
  std::shared_ptr<Tensor> tensor10 = std::make_shared<Tensor>(Tensor10);
  Tensor Tensor11;
  std::shared_ptr<Tensor> tensor11 = std::make_shared<Tensor>(Tensor11);
  SubAxis subaxis_a;
  auto a = std::make_unique<SubAxis>(subaxis_a);
  SubAxis subaxis_b;
  auto b = std::make_unique<SubAxis>(subaxis_b);
  auto A = ge::expression::Expression::CreateExpression("A");
  auto B = ge::expression::Expression::CreateExpression("B");
  auto AA = ge::expression::Expression::CreateExpression("AA");
  auto BB = ge::expression::Expression::CreateExpression("BB");
  a->name = "a";
  b->name = "b";
  tensor10->name = "Load_input";
  tensor10->dim_info = {a.get(), b.get()};
  tensor10->repeat = {A, B};
  tensor10->stride = {AA, BB};
  tensor11->name = "Load_output";
  tensor11->dim_info = {a.get(), b.get()};
  tensor11->repeat = {A, B};
  tensor11->stride = {AA, BB};
  Load.name = "Load";
  Load.node_type = "Load";
  Load.inputs = {tensor10};
  Load.outputs = {tensor11};

  auto tuning_space_ = MakeShared<TuningSpace>();
  tuning_space_->node_infos = {MatMul, Load};
  tuning_space_->sub_axes.emplace_back(std::move(m));
  tuning_space_->sub_axes.emplace_back(std::move(k));
  tuning_space_->sub_axes.emplace_back(std::move(n));
  tuning_space_->sub_axes.emplace_back(std::move(a));
  tuning_space_->sub_axes.emplace_back(std::move(b));
  //End Define

  //Define Modelinfo
  ModelInfo model_info;
  AttAxis att_m;
  std::shared_ptr<AttAxis> attaxis_m = std::make_shared<AttAxis>(att_m);
  AttAxis att_k;
  std::shared_ptr<AttAxis> attaxis_k = std::make_shared<AttAxis>(att_k);
  AttAxis att_n;
  std::shared_ptr<AttAxis> attaxis_n = std::make_shared<AttAxis>(att_n);
  AttAxis att_a;
  std::shared_ptr<AttAxis> attaxis_a = std::make_shared<AttAxis>(att_a);
  AttAxis att_b;
  std::shared_ptr<AttAxis> attaxis_b = std::make_shared<AttAxis>(att_b);
  attaxis_m->name = "m";
  attaxis_k->name = "k";
  attaxis_n->name = "n";
  attaxis_a->name = "a";
  attaxis_b->name = "b";
  model_info.arg_list = {attaxis_m, attaxis_k, attaxis_n, attaxis_a, attaxis_b};
  //End Define

  ArgListReorderManager arg_list_manager(tuning_space_);
  arg_list_manager.ReorderArgList(model_info.arg_list);
  std::string res;
  for (auto arg : model_info.arg_list) {
    res += arg->name;
    res += "\n";
  }
  EXPECT_EQ(res, "k\nn\nb\nm\na\n");
}
} // namespace att