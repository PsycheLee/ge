#include "gtest/gtest.h"
#include "base/base_types.h"
#include "base/model_info.h"
#define private public
#include "generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.h"
#include <symengine/functions.h>
#include <symengine/simplify.h>
#include <symengine/integer.h>
#include <symengine/real_double.h>
using namespace att;

class TestAxesReorderSolverGen : public ::testing::Test {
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

TEST_F(TestAxesReorderSolverGen, TEST_ARRANGE)
{
  Expr x0 = CreateExpr("x0");
  Expr x1 = CreateExpr("x1");
  std::vector<Expr> cut_cons;
  std::vector<Expr> input_args;
  std::map<HardwareDef, Expr> hardware_cons;
  std::map<Expr, uint32_t, ExprCmp> arg_align_map;
  std::map<Expr, uint32_t, ExprCmp> const_args;
  std::map<Expr, uint32_t, ExprCmp> axis_priority;
  std::map<Expr, std::vector<Expr>, ExprCmp> from_axes_map;
  arg_align_map[x0] = 16;
  cut_cons.emplace_back(x0 - x1);
  hardware_cons[HardwareDef::L2] = x0 + x1;
  from_axes_map[x0] = {x1};
  axis_priority[x0] = 1;
  axis_priority[x1] = 2;

  AxesReorderSolverGen solver_gen("case_test", "TilingData");
  solver_gen.SetArgAlignMap(arg_align_map);
  solver_gen.SetTotalCutCons(cut_cons);
  solver_gen.SetBufferUseAlg(hardware_cons);
  solver_gen.SetConstArgs(const_args);
  solver_gen.SetInputArgs(input_args);
  solver_gen.SetFromAxesMap(from_axes_map);
  solver_gen.SetVarPriority(axis_priority);
  solver_gen.Arrange();
  
  auto vars = solver_gen.local_buffer_tiling_vars_;
  EXPECT_NE(vars.size(), 0);
  EXPECT_EQ(Str(vars[0]), "x0");
}

TEST_F(TestAxesReorderSolverGen, TEST_GEN_SOLVER)
{
  Expr x0 = CreateExpr("x0");
  Expr x1 = CreateExpr("x1");
  std::vector<Expr> cut_cons;
  std::vector<Expr> input_args;
  std::map<HardwareDef, Expr> hardware_cons;
  std::map<Expr, uint32_t, ExprCmp> arg_align_map;
  std::map<Expr, uint32_t, ExprCmp> const_args;
  std::map<Expr, uint32_t, ExprCmp> axis_priority;
  std::map<Expr, std::vector<Expr>, ExprCmp> from_axes_map;
  arg_align_map[x0] = 16;
  cut_cons.emplace_back(x0 - x1);
  hardware_cons[HardwareDef::L2] = x0 + x1;
  from_axes_map[x0] = {x1};
  axis_priority[x0] = 2;
  axis_priority[x1] = 1;

  AxesReorderSolverGen solver_gen("case_test", "TilingData");
  solver_gen.SetArgAlignMap(arg_align_map);
  solver_gen.SetTotalCutCons(cut_cons);
  solver_gen.SetBufferUseAlg(hardware_cons);
  solver_gen.SetConstArgs(const_args);
  solver_gen.SetInputArgs(input_args);
  solver_gen.SetFromAxesMap(from_axes_map);
  solver_gen.SetVarPriority(axis_priority);
  solver_gen.Arrange();

  auto vars = solver_gen.local_buffer_tiling_vars_;
  EXPECT_EQ(Str(vars[0]), "x1");

  std::string impl_code = solver_gen.GenSolverFuncImpl();
  std::string invoke_code = solver_gen.GenSolverFuncInvoke();
  EXPECT_NE(impl_code, "");
  EXPECT_NE(invoke_code, "");
}

TEST_F(TestAxesReorderSolverGen, TEST_GEN_SOLVER_case2)
{
  Expr x0 = CreateExpr("x0");
  Expr x1 = CreateExpr("block_dim");
  std::vector<Expr> cut_cons;
  std::vector<Expr> input_args;
  input_args.emplace_back(x1);
  std::map<HardwareDef, Expr> hardware_cons;
  std::map<Expr, uint32_t, ExprCmp> arg_align_map;
  std::map<Expr, uint32_t, ExprCmp> const_args;
  std::map<Expr, uint32_t, ExprCmp> axis_priority;
  std::map<Expr, std::vector<Expr>, ExprCmp> from_axes_map;
  arg_align_map[x0] = 16;
  cut_cons.emplace_back(x0 - x1);
  hardware_cons[HardwareDef::L2] = x0 + x1;
  from_axes_map[x0] = {x1};
  axis_priority[x0] = 2;
  axis_priority[x1] = 1;

  AxesReorderSolverGen solver_gen("case_test", "TilingData");
  solver_gen.SetArgAlignMap(arg_align_map);
  solver_gen.SetTotalCutCons(cut_cons);
  solver_gen.SetBufferUseAlg(hardware_cons);
  solver_gen.SetConstArgs(const_args);
  solver_gen.SetInputArgs(input_args);
  solver_gen.SetFromAxesMap(from_axes_map);
  solver_gen.SetVarPriority(axis_priority);
  solver_gen.Arrange();

  auto vars = solver_gen.local_buffer_tiling_vars_;

  std::string impl_code = solver_gen.GenSolverClassImpl();
  std::string invoke_code = solver_gen.GenSolverFuncInvoke();
  EXPECT_NE(impl_code, "");
  EXPECT_NE(invoke_code, "");
}

TEST_F(TestAxesReorderSolverGen, GenUpperBoundFunc_ConstExpr) {
    Expr var = CreateExpr("var");
    AxesReorderSolverGen solver_gen("case_test", "TilingData");
    solver_gen.from_axes_map_[var] = {CreateExpr(2), CreateExpr(3)};
    
    std::string result = solver_gen.GenUpperBoundFunc(var);
    
    std::string expected = R"(    GetUpperBoundFuncPtr var_upper_bound = [](Variable **parent_vars) {
      int64_t upper_bound = 1;
      upper_bound *= 2;
      upper_bound *= 3;
      return upper_bound;
    };
    var.upper_bound = var_upper_bound;
)";
    EXPECT_EQ(result, expected);
}

TEST_F(TestAxesReorderSolverGen, GenUpperBoundInfo_ConstExpr) {
    Expr var = CreateExpr("var");
    AxesReorderSolverGen solver("case_test", "TilingData");
    solver.from_axes_map_[var] = {CreateExpr(5)}; // Constant expression
    EXPECT_EQ(solver.GenUpperBoundInfo(var), "");
}

TEST_F(TestAxesReorderSolverGen, InitiateArgs_MixedValidInvalidArgs) {
    // Setup test data with mixed valid and invalid args
    AxesReorderSolverGen solver_("case_test", "TilingData");
    Expr valid = CreateExpr("valid");
    Expr invalid = CreateExpr("invalid");
    solver_.input_args_ = {valid, invalid};
    solver_.input_align_ = {{valid, 4}, {invalid, 1}}; // One needs alignment
    solver_.mc_args_ = {};
    solver_.local_buffer_tiling_vars_ = {};

    // Expected output
    std::string expected = 
        "    Variable valid;\n"
        "    valid.value = (tiling_data.get_valid() + 4 - 1) / 4 * 4;\n"
        "    Variable invalid;\n"
        "    invalid.value = tiling_data.get_invalid();\n";

    std::string result = solver_.InitiateArgs();
    EXPECT_EQ(result, expected);
}

TEST_F(TestAxesReorderSolverGen, NeitherInPriorityMap) {
    // Neither expression in priority map
    // Should use string comparison
    Expr expr1 = CreateExpr("var1");
    Expr expr2 = CreateExpr("var2");
    Expr expr3 = CreateExpr("var3");
    Expr expr4 = CreateExpr("var4");
    AxesReorderSolverGen solver("case_test", "TilingData");
    solver.VarCmp(expr1, expr2);
}

TEST_F(TestAxesReorderSolverGen, GenUpperBoundFunc_ConstantAxes) {
    // Test with constant axes
    Expr var = CreateExpr("test_var");
    AxesReorderSolverGen solver("case_test", "TilingData");
    solver.from_axes_map_[var] = {CreateExpr(2), CreateExpr(3), CreateExpr(5)};
    
    std::string expected = R"(    GetUpperBoundFuncPtr test_var_upper_bound = [](Variable **parent_vars) {
      int64_t upper_bound = 1;
      upper_bound *= 2;
      upper_bound *= 3;
      upper_bound *= 5;
      return upper_bound;
    };
    test_var.upper_bound = test_var_upper_bound;
)";
  EXPECT_EQ(solver.GenUpperBoundFunc(var), expected);
}

TEST_F(TestAxesReorderSolverGen, HandlesBothVars) {
    std::vector<Expr> tiling_vars = {CreateExpr("t_var1"), CreateExpr("t_var2")};
    std::vector<Expr> cons_vars = {CreateExpr("c_var1"), CreateExpr("c_var2")};
    AxesReorderSolverGen solver("case_test", "TilingData");
    Expr cons;
    std::string result = solver.GenConsFunc(0, ConsType::BUFFER, cons, tiling_vars, cons_vars);
    EXPECT_NE(result, "");
}