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

TEST_F(TestArgListReorderManager, testReorderArgList)
{
  //Define TuningSpace
  NodeInfo node0;
  Tensor Tensor00;
  std::shared_ptr<Tensor> tensor00 = std::make_shared<Tensor>(Tensor00);
  Tensor Tensor01;
  std::shared_ptr<Tensor> tensor01 = std::make_shared<Tensor>(Tensor01);
  Tensor Tensor02;
  std::shared_ptr<Tensor> tensor02 = std::make_shared<Tensor>(Tensor02);
  SubAxis a1t;
  std::shared_ptr<SubAxis> subaxis_a1t = std::make_shared<SubAxis>(a1t);
  SubAxis b1t;
  std::shared_ptr<SubAxis> subaxis_b1t = std::make_shared<SubAxis>(b1t);
  SubAxis k1;
  std::shared_ptr<SubAxis> subaxis_k1 = std::make_shared<SubAxis>(k1);
  SubAxis unreged0;
  std::shared_ptr<SubAxis> subaxis_unreged0 = std::make_shared<SubAxis>(unreged0);
  SubAxis unreged1;
  std::shared_ptr<SubAxis> subaxis_unreged1 = std::make_shared<SubAxis>(unreged1); 

  NodeInfo node1;
  Tensor Tensor10;
  std::shared_ptr<Tensor> tensor10 = std::make_shared<Tensor>(Tensor10);
  Tensor Tensor11;
  std::shared_ptr<Tensor> tensor11 = std::make_shared<Tensor>(Tensor11);
  Tensor Tensor12;
  std::shared_ptr<Tensor> tensor12 = std::make_shared<Tensor>(Tensor12);
  SubAxis a1;
  std::shared_ptr<SubAxis> subaxis_a1 = std::make_shared<SubAxis>(a1);
  SubAxis b1;
  std::shared_ptr<SubAxis> subaxis_b1 = std::make_shared<SubAxis>(b1);

  NodeInfo node2;
  Tensor Tensor20;
  std::shared_ptr<Tensor> tensor20 = std::make_shared<Tensor>(Tensor20);
  Tensor Tensor21;
  std::shared_ptr<Tensor> tensor21 = std::make_shared<Tensor>(Tensor21);
  Tensor Tensor22;
  std::shared_ptr<Tensor> tensor22 = std::make_shared<Tensor>(Tensor22);
  SubAxis a1tt;
  std::shared_ptr<SubAxis> subaxis_a1tt = std::make_shared<SubAxis>(a1tt);
  SubAxis b1tt;
  std::shared_ptr<SubAxis> subaxis_b1tt = std::make_shared<SubAxis>(b1tt);

  //创建node0 
  //input : [a1t, k1, unreged0][k1, b1t, unreged1]
  //repeat :[A1T, K1, UNREGED0][K1, B1T, UNREGED1]
  //stride :[A, B, C] [B, D, E]
  //output : [a1t, b1t, unreged0, unreged1, k1]
  //repeat : [A1T, B1T, UNREGED0, UNREGED1, ONE]
  //stride : [A, D, C, E, ZERO]
  auto A1T = ge::expression::Expression::CreateExpression("A1T");
  auto K1 = ge::expression::Expression::CreateExpression("K1");
  auto UNREGED0 = ge::expression::Expression::CreateExpression("UNREGED0");
  auto B1T = ge::expression::Expression::CreateExpression("B1T");
  auto UNREGED1 = ge::expression::Expression::CreateExpression("UNREGED1");
  auto A = ge::expression::Expression::CreateExpression("A");
  auto B = ge::expression::Expression::CreateExpression("B");
  auto C = ge::expression::Expression::CreateExpression("C");
  auto D = ge::expression::Expression::CreateExpression("D");
  auto E = ge::expression::Expression::CreateExpression("E");
  auto ONE = ge::expression::Expression::CreateExpression(1, "ONE");
  auto ZERO = ge::expression::Expression::CreateExpression(0, "ZERO");
  subaxis_a1t->name = "a1t";
  subaxis_a1t->parent_axis.emplace_back(subaxis_a1);
  subaxis_k1->name = "k1";
  subaxis_b1t->name = "b1t";
  subaxis_b1t->parent_axis.emplace_back(subaxis_b1);
  subaxis_unreged0->name = "unreged0";
  subaxis_unreged1->name = "unreged1";
  tensor00->name = "node0_input_0";
  tensor00->dim_info = {subaxis_a1t, subaxis_k1, subaxis_unreged0};
  tensor00->repeat = {A1T, K1, UNREGED0};
  tensor00->stride = {A, B, C};
  tensor01->name = "node0_input_1";
  tensor01->dim_info = {subaxis_k1, subaxis_b1t, subaxis_unreged1};
  tensor01->repeat = {K1, B1T, UNREGED1};
  tensor01->stride = {B, D, E};
  tensor02->name = "node0_output_0";
  tensor02->dim_info = {subaxis_a1t, subaxis_b1t, subaxis_unreged0, subaxis_unreged1, subaxis_k1};
  tensor02->repeat = {A1T, B1T, UNREGED0, UNREGED1, ONE};
  tensor02->stride = {A, D, C, E, ZERO};
  node0.name = "node0";
  node0.node_type = "node0";
  node0.inputs = {tensor00, tensor01};
  node0.outputs = {tensor02};

  //创建node1
  //input : [a1, b1][a1, b1]
  //repeat : [A1, B1][A1, B1]
  //stride : [F, G][F, G]
  //output : [a1, b1]
  //repeat : [A1, B1]
  //stride : [F, G]
  auto A1 = ge::expression::Expression::CreateExpression("A1");
  auto B1 = ge::expression::Expression::CreateExpression("B1");
  auto F = ge::expression::Expression::CreateExpression("F");
  auto G = ge::expression::Expression::CreateExpression("G");
  subaxis_a1->name = "a1";
  subaxis_b1->name = "b1";
  tensor10->name = "node1_input_0";
  tensor10->dim_info = {subaxis_a1, subaxis_b1};
  tensor10->repeat = {A1, B1};
  tensor10->stride = {F, G};
  tensor11->name = "node1_input_1";
  tensor11->dim_info = {subaxis_a1, subaxis_b1};
  tensor11->repeat = {A1, B1};
  tensor11->stride = {F, G};
  tensor12->name = "node1_output_0";
  tensor12->dim_info = {subaxis_a1, subaxis_b1};
  tensor12->repeat = {A1, B1};   
  tensor12->stride = {F, G};
  node1.name = "node1";
  node1.node_type = "node1";
  node1.inputs = {tensor10, tensor11};
  node1.outputs = {tensor12};

  //创建node2
  //input : [a1tt, b1tt][a1tt, b1tt]
  //repeat : [A1TT, B1TT][A1TT, B1TT]
  //stride : [H, I][H, I]
  //output : [a1tt, b1tt]
  //repeat : [A1TT, B1TT]
  //stride : [H, I]
  auto A1TT = ge::expression::Expression::CreateExpression("A1TT");
  auto B1TT = ge::expression::Expression::CreateExpression("B1TT");
  auto H = ge::expression::Expression::CreateExpression("H");
  auto I = ge::expression::Expression::CreateExpression("I");
  subaxis_a1tt->name = "a1tt";
  subaxis_a1tt->parent_axis.emplace_back(subaxis_a1t);
  subaxis_b1tt->name = "b1tt";
  subaxis_b1tt->parent_axis.emplace_back(subaxis_b1t);
  tensor20->name = "node2_input_0";
  tensor20->dim_info = {subaxis_a1tt, subaxis_b1tt};
  tensor20->repeat = {A1TT, B1TT};
  tensor20->stride = {H, I};
  tensor21->name = "node2_input_1";
  tensor21->dim_info = {subaxis_a1tt, subaxis_b1tt};
  tensor21->repeat = {A1TT, B1TT};
  tensor21->stride = {H, I};
  tensor22->name = "node2_output_0";
  tensor22->dim_info = {subaxis_a1tt, subaxis_b1tt};
  tensor22->repeat = {A1TT, B1TT};
  tensor22->stride = {H, I};
  node2.name = "node2";
  node2.node_type = "node2";
  node2.inputs = {tensor20, tensor21};
  node2.outputs = {tensor22};

  TuningSpace tuning_space;
  std::shared_ptr<TuningSpace> tuning_space_ = std::make_shared<TuningSpace>(tuning_space);
  tuning_space_->node_infos.emplace_back(node0);
  tuning_space_->node_infos.emplace_back(node1);
  tuning_space_->node_infos.emplace_back(node2);
  tuning_space_->sub_axes.emplace_back(subaxis_a1t);
  tuning_space_->sub_axes.emplace_back(subaxis_k1);
  tuning_space_->sub_axes.emplace_back(subaxis_b1t);
  tuning_space_->sub_axes.emplace_back(subaxis_a1);
  tuning_space_->sub_axes.emplace_back(subaxis_b1);
  tuning_space_->sub_axes.emplace_back(subaxis_a1tt);
  tuning_space_->sub_axes.emplace_back(subaxis_b1tt);
  tuning_space_->sub_axes.emplace_back(subaxis_unreged0);
  tuning_space_->sub_axes.emplace_back(subaxis_unreged1);
  //End Define

  //定义modelinfo
  ModelInfo model_info;
  AttAxis att_a1t;
  std::shared_ptr<AttAxis> attaxis_a1t = std::make_shared<AttAxis>(att_a1t);
  AttAxis att_k1;
  std::shared_ptr<AttAxis> attaxis_k1 = std::make_shared<AttAxis>(att_k1);
  AttAxis att_unreged0;
  std::shared_ptr<AttAxis> attaxis_unreged0 = std::make_shared<AttAxis>(att_unreged0);
  AttAxis att_unreged1;
  std::shared_ptr<AttAxis> attaxis_unreged1 = std::make_shared<AttAxis>(att_unreged1);
  AttAxis att_b1t;
  std::shared_ptr<AttAxis> attaxis_b1t = std::make_shared<AttAxis>(att_b1t); 
  AttAxis att_a1;
  std::shared_ptr<AttAxis> attaxis_a1 = std::make_shared<AttAxis>(att_a1); 
  AttAxis att_b1;
  std::shared_ptr<AttAxis> attaxis_b1 = std::make_shared<AttAxis>(att_b1); 
  AttAxis att_a1tt;
  std::shared_ptr<AttAxis> attaxis_a1tt = std::make_shared<AttAxis>(att_a1tt); 
  AttAxis att_b1tt;
  std::shared_ptr<AttAxis> attaxis_b1tt = std::make_shared<AttAxis>(att_b1tt); 

  attaxis_a1t->name = "a1t";
  attaxis_a1t->from_axis.emplace_back(attaxis_a1);
  attaxis_k1->name = "k1";
  attaxis_unreged0->name = "unreged0";
  attaxis_unreged1->name = "unreged1";
  attaxis_b1t->name = "b1t";
  attaxis_b1t->from_axis.emplace_back(attaxis_b1);
  attaxis_a1->name = "a1";
  attaxis_b1->name = "b1";
  attaxis_a1tt->name = "a1tt";
  attaxis_a1tt->from_axis.emplace_back(attaxis_a1t);
  attaxis_b1tt->name = "b1tt";
  attaxis_b1tt->from_axis.emplace_back(attaxis_b1t);
  model_info.arg_list.emplace_back(attaxis_a1t);
  model_info.arg_list.emplace_back(attaxis_k1);
  model_info.arg_list.emplace_back(attaxis_unreged0);
  model_info.arg_list.emplace_back(attaxis_unreged1);
  model_info.arg_list.emplace_back(attaxis_b1t);
  model_info.arg_list.emplace_back(attaxis_a1);
  model_info.arg_list.emplace_back(attaxis_b1);
  model_info.arg_list.emplace_back(attaxis_a1tt);
  model_info.arg_list.emplace_back(attaxis_b1tt);
  //End Define

  //进行轴排序
  ArgListReorderManager arg_list_manager(tuning_space_);
  arg_list_manager.ReorderArgList(model_info.arg_list);
  std::string res;
  for (auto arg : model_info.arg_list) {
    res += arg->name;
    res += "\n";
  }
  EXPECT_EQ(res, "k1\nb1\na1\nunreged0\nunreged1\na1t\nb1t\nb1tt\na1tt\n");
}
} // namespace att