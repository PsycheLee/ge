#include "gtest/gtest.h"
#include <fstream>
#include "base/base_expr.h"
#include "base/att_expr.h"
#include "base/model_info.h"
#include "test_expr/test_stub.h"
#include "stub/stub_model_info.h"
#define private public
#include "generator/preprocess/args_manager.h"

using namespace att;

class TestArgManager : public ::testing::Test {
 public:
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  
  void SetUp() override {
    model_info_ = CreateModelInfo();
  }

  void TearDown() override {
  }
 ModelInfo model_info_;
};

std::set<std::string> GetVarsName(const std::vector<Expr>& args)
{
  std::set<std::string> vars_set;
  for (const auto arg : args) {
    DUMPS(arg->Str());
    vars_set.insert(arg->Str());
  }
  return vars_set;
}

TEST_F(TestArgManager, test_split_args) {
  ModelInfo model_info;
  Expr s0 = Var("s0");
  Expr s1 = Var("s1");
  SymVarInfoPtr sym_m = std::make_shared<SymVarInfo>(Mul(s0, s1));
  AttAxisPtr z0 = std::make_shared<AttAxis>();
  z0->axis_pos = AxisPosition::ORIGIN;
  z0->size = sym_m;
  model_info.arg_list.emplace_back(z0);
  ArgsManager args_manager(model_info);
  EXPECT_TRUE(args_manager.Process(true));
  auto input_args = args_manager.GetInputVars();
  std::set<std::string> target_search_args = {"s0", "s1"};
  for (auto input_arg : input_args) {
    EXPECT_TRUE(target_search_args.find(input_arg->Str()) != target_search_args.end());
  }
}

TEST_F(TestArgManager, process_no_replace)
{
  ArgsManager args_manager(model_info_);
  EXPECT_TRUE(args_manager.Process(false));
  auto search_args = args_manager.GetSearchableVars();
  auto search_args_set = GetVarsName(search_args);
  std::set<std::string> target_search_args = {"tilem_size", "stepm_size", "basem_size",
                                              "tilen_size", "stepn_size", "basen_size"};
  EXPECT_TRUE(search_args_set == target_search_args);

  auto input_args = args_manager.GetInputVars();
  auto input_args_set = GetVarsName(input_args);
  std::set<std::string> target_input_args = {"m_size", "n_size"};
  EXPECT_TRUE(input_args_set == target_input_args);

  auto const_args = args_manager.GetConstVars();
  std::map<std::string, uint32_t> const_values;
  for (const auto const_var : const_args) {
    const_values[const_var.first->Str()] = const_var.second;
  }
  std::map<std::string, uint32_t> target_const_args = {{"k_size", 128}};
  EXPECT_TRUE(const_values == target_const_args);

  auto l0a_args = args_manager.GetSearchableVars(HardwareDef::L0A);
  EXPECT_FALSE(l0a_args.empty());
  auto l0a_args_set = GetVarsName(l0a_args);
  std::set<std::string> target_l0a_args = {"basem_size"};
  EXPECT_TRUE(l0a_args_set == target_l0a_args);

  auto l0b_args = args_manager.GetSearchableVars(HardwareDef::L0B);
  auto l0b_args_set = GetVarsName(l0b_args);
  std::set<std::string> target_l0b_args = {"basen_size"};
  EXPECT_TRUE(l0b_args_set == target_l0b_args);

  auto l0c_args = args_manager.GetSearchableVars(HardwareDef::L0C);
  auto l0c_args_set = GetVarsName(l0c_args);
  std::set<std::string> target_l0c_args = {"basem_size", "basen_size"};
  EXPECT_TRUE(l0c_args_set == target_l0c_args);

  auto l1_args = args_manager.GetSearchableVars(HardwareDef::L1);
  auto l1_args_set = GetVarsName(l1_args);
  std::set<std::string> target_l1_args = {"stepm_size", "stepn_size"};
  EXPECT_TRUE(l1_args_set == target_l1_args);

  auto l2_args = args_manager.GetSearchableVars(HardwareDef::L2);
  auto l2_args_set = GetVarsName(l2_args);
  std::set<std::string> target_l2_args = {"tilem_size", "tilen_size"};
  EXPECT_TRUE(l2_args_set == target_l2_args);

  auto core_args = args_manager.GetSearchableVars(HardwareDef::CORENUM);
  auto core_args_set = GetVarsName(core_args);
  std::set<std::string> target_core_args = {"stepm_size", "stepn_size"};
  EXPECT_TRUE(core_args_set == target_core_args);

  auto replaced_vars = args_manager.GetVarsRelations();
  EXPECT_TRUE(replaced_vars.empty());
  auto replaced_expr = args_manager.GetExprRelations();
  EXPECT_TRUE(replaced_expr.empty());
  auto solved_expr = args_manager.GetSolvedVars();
  EXPECT_TRUE(solved_expr.empty());

  auto baseM_scopes = args_manager.GetRelatedHardware(Var("basem_size"));
  std::vector<HardwareDef> target_baseM_scopes{HardwareDef::L0A, HardwareDef::L0C};
  EXPECT_TRUE(baseM_scopes == target_baseM_scopes);

  auto baseN_scopes = args_manager.GetRelatedHardware(Var("basen_size"));
  std::vector<HardwareDef> target_baseN_scopes{HardwareDef::L0B, HardwareDef::L0C};
  EXPECT_TRUE(baseN_scopes == target_baseN_scopes);

  auto total_scope_cons = args_manager.GetTotalHardwareCons();
  EXPECT_EQ(total_scope_cons.size(), 6);

  auto l0a_occupy = args_manager.GetUsedHardwareInfo(HardwareDef::L0A);
  DUMPS(l0a_occupy->Str());
  DUMPS(total_scope_cons[HardwareDef::L0A]->Str());
  EXPECT_TRUE(l0a_occupy->Eq(total_scope_cons[HardwareDef::L0A]));
  auto l0b_occupy = args_manager.GetUsedHardwareInfo(HardwareDef::L0B);
  DUMPS(l0b_occupy->Str());
  DUMPS(total_scope_cons[HardwareDef::L0B]->Str());
  EXPECT_TRUE(l0b_occupy->Eq(total_scope_cons[HardwareDef::L0B]));
  EXPECT_TRUE(l0a_occupy->Contains(Var("basem_size")));
  EXPECT_TRUE(l0b_occupy->Contains(Var("basen_size")));

  auto total_cut_cons = args_manager.GetTotalCutCons();
  EXPECT_EQ(total_cut_cons.size(), 4);
  DUMPS(total_cut_cons[0]->Str());
  EXPECT_EQ(total_cut_cons[0]->GetOpType(), OperationType::OP_ADD);

  auto objs = args_manager.GetObjectFunc();
  EXPECT_EQ(objs.size(), 2);

  EXPECT_EQ(args_manager.GetAncestor(Var("basem_size"))[0]->Str(), "m_size");
  EXPECT_EQ(args_manager.GetAncestor(Var("stepm_size"))[0]->Str(), "m_size");
  EXPECT_EQ(args_manager.GetAncestor(Var("tilem_size"))[0]->Str(), "m_size");
  EXPECT_EQ(args_manager.GetAncestor(Var("k_size"))[0]->Str(), "k_size");

  EXPECT_TRUE(args_manager.GetMaxValue(Var("basem_size"))->Eq(Var("m_size")));
  EXPECT_TRUE(args_manager.GetMaxValue(Var("stepm_size"))->Eq(Var("m_size")));
  EXPECT_TRUE(args_manager.GetMaxValue(Var("tilem_size"))->Eq(Var("m_size")));

  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("basem_size"))->Eq(Var("m_size")));
  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("stepm_size"))->Eq(IntImm(16)));   // align
  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("tilem_size"))->Eq(IntImm(16)));   // align
  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("k_size"))->Eq(IntImm(128)));

  EXPECT_TRUE(args_manager.GetParentVars(Var("basem_size"))[0]->Eq(Var("stepm_size")));
  DUMPS(args_manager.GetParentVars(Var("basem_size"))[0]->Str());
  EXPECT_TRUE(args_manager.GetParentVars(Var("stepm_size"))[0]->Eq(Var("tilem_size")));
  DUMPS(args_manager.GetParentVars(Var("stepm_size"))[0]->Str());
  EXPECT_TRUE(args_manager.GetParentVars(Var("tilem_size"))[0]->Eq(Var("m_size")));
  EXPECT_TRUE(args_manager.GetParentVars(Var("m_size")).empty());

  auto innerest_dims = args_manager.GetNodeInnerestDimSizes();
  auto innerest_dims_set = GetVarsName(innerest_dims);
  std::set<std::string> target_innerest_dims = {"tilem_size", "stepm_size", "basem_size",
                                                "tilen_size", "stepn_size", "basen_size"};
  EXPECT_TRUE(innerest_dims_set == target_innerest_dims);
}

TEST_F(TestArgManager, process_do_replace)
{
  ArgsManager args_manager(model_info_);
  EXPECT_TRUE(args_manager.Process(true));
  EXPECT_EQ(args_manager.GetTilingCaseId(), 0);
  auto search_args = args_manager.GetSearchableVars();
  auto search_args_set = GetVarsName(search_args);
  std::set<std::string> target_search_args = {"tilem_size_div_align", "stepm_size_div_align",
                                              "basem_size_base", "tilen_size_div_align",
                                              "stepn_size_div_align", "basen_size_base"};
  EXPECT_TRUE(search_args_set == target_search_args);

  auto input_args = args_manager.GetInputVars();
  auto input_args_set = GetVarsName(input_args);
  std::set<std::string> target_input_args = {"m_size", "n_size"};
  EXPECT_TRUE(input_args_set == target_input_args);

  auto const_args = args_manager.GetConstVars();
  std::map<std::string, uint32_t> const_values;
  for (const auto const_var : const_args) {
    const_values[const_var.first->Str()] = const_var.second;
  }
  std::map<std::string, uint32_t> target_const_args = {{"k_size", 128}};
  EXPECT_TRUE(const_values == target_const_args);

  auto l0a_args = args_manager.GetSearchableVars(HardwareDef::L0A);
  EXPECT_FALSE(l0a_args.empty());
  auto l0a_args_set = GetVarsName(l0a_args);
  std::set<std::string> target_l0a_args = {"basem_size_base"};
  EXPECT_TRUE(l0a_args_set == target_l0a_args);

  auto l0b_args = args_manager.GetSearchableVars(HardwareDef::L0B);
  auto l0b_args_set = GetVarsName(l0b_args);
  std::set<std::string> target_l0b_args = {"basen_size_base"};
  EXPECT_TRUE(l0b_args_set == target_l0b_args);

  auto l0c_args = args_manager.GetSearchableVars(HardwareDef::L0C);
  auto l0c_args_set = GetVarsName(l0c_args);
  std::set<std::string> target_l0c_args = {"basem_size_base", "basen_size_base"};
  EXPECT_TRUE(l0c_args_set == target_l0c_args);

  auto l1_args = args_manager.GetSearchableVars(HardwareDef::L1);
  auto l1_args_set = GetVarsName(l1_args);
  std::set<std::string> target_l1_args = {"stepm_size_div_align", "stepn_size_div_align"};
  EXPECT_TRUE(l1_args_set == target_l1_args);

  auto l2_args = args_manager.GetSearchableVars(HardwareDef::L2);
  auto l2_args_set = GetVarsName(l2_args);
  std::set<std::string> target_l2_args = {"tilem_size_div_align", "tilen_size_div_align"};
  EXPECT_TRUE(l2_args_set == target_l2_args);

  auto core_args = args_manager.GetSearchableVars(HardwareDef::CORENUM);
  auto core_args_set = GetVarsName(core_args);
  std::set<std::string> target_core_args = {"stepm_size_div_align", "stepn_size_div_align"};
  EXPECT_TRUE(core_args_set == target_core_args);

  auto replaced_vars = args_manager.GetVarsRelations();
  EXPECT_FALSE(replaced_vars.empty());
  for (auto replaced_var : replaced_vars) {
    DUMPS("new var: " + replaced_var.first->Str() + " -- old vars: " + replaced_var.second->Str());
  }
  auto replaced_expr = args_manager.GetExprRelations();
  for (auto replaced_var : replaced_expr) {
    DUMPS("olg var: " + replaced_var.first->Str() + " -- new exprs: " + replaced_var.second->Str());
  }
  EXPECT_FALSE(replaced_expr.empty());
  auto solved_expr = args_manager.GetSolvedVars();
  EXPECT_TRUE(solved_expr.empty());

  auto baseM_scopes = args_manager.GetRelatedHardware(Var("basem_size_base"));
  std::vector<HardwareDef> target_baseM_scopes{HardwareDef::L0A, HardwareDef::L0C};
  EXPECT_TRUE(baseM_scopes == target_baseM_scopes);

  auto baseN_scopes = args_manager.GetRelatedHardware(Var("basen_size_base"));
  std::vector<HardwareDef> target_baseN_scopes{HardwareDef::L0B, HardwareDef::L0C};
  EXPECT_TRUE(baseN_scopes == target_baseN_scopes);

  auto stepN_scopes = args_manager.GetRelatedHardware(Var("stepn_size_div_align"));
  std::vector<HardwareDef> target_stepN_scopes{HardwareDef::L1, HardwareDef::CORENUM};
  EXPECT_TRUE(stepN_scopes == target_stepN_scopes);

  auto total_scope_cons = args_manager.GetTotalHardwareCons();
  EXPECT_EQ(total_scope_cons.size(), 6);

  auto l0a_occupy = args_manager.GetUsedHardwareInfo(HardwareDef::L0A);
  EXPECT_TRUE(l0a_occupy->Eq(total_scope_cons[HardwareDef::L0A]));
  auto l0b_occupy = args_manager.GetUsedHardwareInfo(HardwareDef::L0B);
  EXPECT_TRUE(l0b_occupy->Eq(total_scope_cons[HardwareDef::L0B]));
  EXPECT_TRUE(l0a_occupy->Contains(Var("basem_size_base")));
  EXPECT_TRUE(l0b_occupy->Contains(Var("basen_size_base")));

  auto total_cut_cons = args_manager.GetTotalCutCons();
  EXPECT_EQ(total_cut_cons.size(), 4);
  DUMPS(total_cut_cons[0]->Str());
  EXPECT_EQ(total_cut_cons[0]->GetOpType(), OperationType::OP_ADD);

  auto objs = args_manager.GetObjectFunc();
  EXPECT_EQ(objs.size(), 2);

  EXPECT_EQ(args_manager.GetAncestor(Var("basem_size_base"))[0]->Str(), "m_size");
  EXPECT_EQ(args_manager.GetAncestor(Var("stepm_size_div_align"))[0]->Str(), "m_size");
  EXPECT_EQ(args_manager.GetAncestor(Var("tilem_size_div_align"))[0]->Str(), "m_size");
  EXPECT_EQ(args_manager.GetAncestor(Var("k_size"))[0]->Str(), "k_size");

  EXPECT_FALSE(args_manager.GetMaxValue(Var("basem_size_base"))->Eq(Var("m_size")));
  EXPECT_FALSE(args_manager.GetMaxValue(Var("stepm_size_div_align"))->Eq(Var("m_size")));
  EXPECT_FALSE(args_manager.GetMaxValue(Var("tilem_size_div_align"))->Eq(Var("m_size")));

  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("basem_size_base"))->Eq(Log(IntImm(2), Div(Var("m_size"), IntImm(16)))));
  DUMPS(args_manager.GetDefaultInitValue(Var("basem_size_base"))->Str());
  EXPECT_FALSE(args_manager.GetDefaultInitValue(Var("stepm_size_div_align"))->Eq(IntImm(16)));   // align
  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("stepm_size_div_align"))->Eq(IntImm(1)));   // align
  DUMPS(args_manager.GetDefaultInitValue(Var("stepm_size_div_align"))->Str());
  EXPECT_FALSE(args_manager.GetDefaultInitValue(Var("tilem_size_div_align"))->Eq(IntImm(16)));
  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("tilem_size_div_align"))->Eq(IntImm(1)));
  DUMPS(args_manager.GetDefaultInitValue(Var("tilem_size_div_align"))->Str());
  EXPECT_TRUE(args_manager.GetDefaultInitValue(Var("k_size"))->Eq(IntImm(128)));

  EXPECT_TRUE(args_manager.GetParentVars(Var("basem_size"))[0]->Eq(Var("stepm_size")));
  DUMPS(args_manager.GetParentVars(Var("basem_size"))[0]->Str());
  EXPECT_TRUE(args_manager.GetParentVars(Var("stepm_size"))[0]->Eq(Var("tilem_size")));
  DUMPS(args_manager.GetParentVars(Var("stepm_size"))[0]->Str());
  EXPECT_TRUE(args_manager.GetParentVars(Var("tilem_size"))[0]->Eq(Var("m_size")));
  EXPECT_TRUE(args_manager.GetParentVars(Var("m_size")).empty());
  EXPECT_FALSE(args_manager.GetParentVars(Var("basem_size_base"))[0]->Eq(Var("stepm_size")));
  DUMPS(args_manager.GetParentVars(Var("basem_size_base"))[0]->Str());

  auto innerest_dims = args_manager.GetNodeInnerestDimSizes();
  auto innerest_dims_set = GetVarsName(innerest_dims);
  std::set<std::string> target_innerest_dims = {"tilem_size_div_align", "stepm_size_div_align",
                                              "basem_size_base", "tilen_size_div_align",
                                              "stepn_size_div_align", "basen_size_base"};
  EXPECT_TRUE(innerest_dims_set == target_innerest_dims);
}

TEST_F(TestArgManager, process_replace_after_no_replace)
{
  ArgsManager args_manager(model_info_);
  EXPECT_TRUE(args_manager.Process(false));
  auto ori_search_args = args_manager.GetSearchableVars();
  auto ori_search_args_set = GetVarsName(ori_search_args);
  std::set<std::string> ori_target_search_args = {"tilem_size", "stepm_size", "basem_size",
                                              "tilen_size", "stepn_size", "basen_size"};
  EXPECT_TRUE(ori_search_args_set == ori_target_search_args);

  auto input_args = args_manager.GetInputVars();
  auto input_args_set = GetVarsName(input_args);
  std::set<std::string> target_input_args = {"m_size", "n_size"};
  EXPECT_TRUE(input_args_set == target_input_args);

  auto const_args = args_manager.GetConstVars();
  std::map<std::string, uint32_t> const_values;
  for (const auto const_var : const_args) {
    const_values[const_var.first->Str()] = const_var.second;
  }
  std::map<std::string, uint32_t> target_const_args = {{"k_size", 128}};
  EXPECT_TRUE(const_values == target_const_args);

  std::vector<Expr> sloved_vars;
  sloved_vars.push_back(Var("basem_size"));
  sloved_vars.push_back(Var("basen_size"));
  args_manager.SetSolvedVars(sloved_vars);
  EXPECT_TRUE(args_manager.DoVarsReplace() == true);
  auto manager_solved_args = args_manager.GetSolvedVars();
  auto manager_solved_args_set = GetVarsName(manager_solved_args);
  std::set<std::string> target_solved_args = {"basem_size", "basen_size"};
  EXPECT_TRUE(manager_solved_args_set == target_solved_args);
  auto search_args = args_manager.GetSearchableVars();
  auto search_args_set = GetVarsName(search_args);
  std::set<std::string> target_search_args = {"tilem_size_div_align", "stepm_size_div_align",
                                              "tilen_size_div_align", "stepn_size_div_align"};
  EXPECT_TRUE(search_args_set == target_search_args);
  auto replaced_vars = args_manager.GetVarsRelations();
  EXPECT_FALSE(replaced_vars.empty());
  for (auto replaced_var : replaced_vars) {
    DUMPS("new var: " + replaced_var.first->Str() + " -- old vars: " + replaced_var.second->Str());
  }
  auto replaced_expr = args_manager.GetExprRelations();
  for (auto replaced_var : replaced_expr) {
    DUMPS("olg var: " + replaced_var.first->Str() + " -- new exprs: " + replaced_var.second->Str());
  }
  EXPECT_FALSE(replaced_expr.empty());
}

TEST_F(TestArgManager, process_replace_dumps) {
  ArgsManager args_manager(model_info_);
  EXPECT_TRUE(args_manager.Process(true));
  auto vars_string = MakeJson(args_manager.vars_infos_);
  std::ofstream out_file("./vars_info_st.json");
  if (out_file.is_open()) {
    out_file << vars_string;
    out_file.close();
  }
}

// int main()
// {
//   ::testing::InitGoogleTest();
//   return RUN_ALL_TESTS();
// }
