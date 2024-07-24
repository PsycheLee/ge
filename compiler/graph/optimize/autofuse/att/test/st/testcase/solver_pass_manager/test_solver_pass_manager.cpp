#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "base/model_info.h"
#include "generator/solver_pass_gen/solver_pass_manager.h"
#include "test/st/testcase/test_expr/stub_model_info.h"
#include <symengine/functions.h>
#include <symengine/simplify.h>
#include <symengine/integer.h>
#include <symengine/real_double.h>
using namespace att;

class TestSolverPassManager : public ::testing::Test {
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

TEST_F(TestSolverPassManager, case0)
{
  ModelInfo modelInfo = CreateModelInfo();
  ArgsManager args_manager(modelInfo);
  att::SolverPassManager manager(args_manager, 0);
  std::vector<att::ArgsManager> args_managers;
  args_managers.emplace_back(args_manager);
  auto res = manager.GenPass();
  std::string base_class = manager.GenCommonBaseClasses(args_managers);
  // std::cout << base_class << std::endl;
  std::string impl_code = res.first;
  std::string invoke_code = res.second;
  std::cout << impl_code << std::endl;
  std::cout << invoke_code << std::endl;
}