#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "generator/solver_pass/src/l0_solver.cpp"
#include <symengine/functions.h>
#include <symengine/simplify.h>
#include <symengine/integer.h>
#include <symengine/real_double.h>
using namespace att;

class MockStL0TileSolver : public L0TileSolver {
  public:
    MockStL0TileSolver() {}
    explicit MockStL0TileSolver(L0TileInput input) : L0TileSolver(input) {}
    void SetL0A(uint32_t value) { L0A_ = value; }
    void SetL0B(uint32_t value) { L0B_ = value; }
    void SetL0C(uint32_t value) { L0C_ = value; }
    bool CheckBufferUseValid() override {
      uint32_t l0A = input_.l0_vars[0].value * input_.l0_vars[2].value * 4;
      uint32_t l0B = input_.l0_vars[2].value * input_.l0_vars[1].value * 4;
      uint32_t l0C = input_.l0_vars[0].value * input_.l0_vars[1].value * 4;
      if (l0A > L0A_ || l0B > L0B_ || l0C > L0C_) {
        return false;
      }
      return true;
    }

  private:
    uint32_t L0A_;
    uint32_t L0B_;
    uint32_t L0C_;
};

class TestL0SolverSt : public ::testing::Test {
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
  MockStL0TileSolver solver;
};

TEST_F(TestL0SolverSt, TEST_CASE_01)
{
  L0Var M;
  L0Var N;
  L0Var K;

  M.max_value = 32;
  M.bind_multicore = 1;
  M.align = 16;
  M.prompt_align = 16;

  N.max_value = 1024;
  N.bind_multicore = 1;
  N.align = 16;
  N.prompt_align = 256;

  K.max_value = 1024;
  K.bind_multicore = 0;
  K.align = 16;
  K.prompt_align = 256;

  L0TileInput input;
  input.l0_vars = new L0Var[3];
  input.l0_vars[0] = M;
  input.l0_vars[1] = N;
  input.l0_vars[2] = K;
  input.size = 3;
  input.core_num = 24;
  uint32_t *best_value = new uint32_t[input.size];
  solver = MockStL0TileSolver(input);
  solver.SetL0A(64 * 1024);
  solver.SetL0B(64 * 1024);
  solver.SetL0C(128 * 1024);
  EXPECT_EQ(solver.Run(), true);
  uint32_t *output = solver.GetOutput();
  EXPECT_NE(output, nullptr);
  EXPECT_EQ(output[0], 16);
  EXPECT_EQ(output[1], 256);
  EXPECT_EQ(output[2], 64);
}

TEST_F(TestL0SolverSt, TEST_CASE_02)
{
  L0Var M;
  L0Var N;
  L0Var K;

  M.max_value = 1024;
  M.bind_multicore = 1;
  M.align = 16;
  M.prompt_align = 16;

  N.max_value = 1024;
  N.bind_multicore = 1;
  N.align = 16;
  N.prompt_align = 256;

  K.max_value = 1024;
  K.bind_multicore = 0;
  K.align = 16;
  K.prompt_align = 256;

  L0TileInput input;
  input.l0_vars = new L0Var[3];
  input.l0_vars[0] = M;
  input.l0_vars[1] = N;
  input.l0_vars[2] = K;
  input.size = 3;
  input.core_num = 24;
  uint32_t *best_value = new uint32_t[input.size];
  solver = MockStL0TileSolver(input);
  solver.SetL0A(64 * 1024);
  solver.SetL0B(64 * 1024);
  solver.SetL0C(128 * 1024);
  EXPECT_EQ(solver.Run(), true);
  uint32_t *output = solver.GetOutput();
  EXPECT_NE(output, nullptr);
  EXPECT_EQ(output[0], 128);
  EXPECT_EQ(output[1], 256);
  EXPECT_EQ(output[2], 64);
}


TEST_F(TestL0SolverSt, TEST_CASE_03)
{
  L0Var M;
  L0Var N;
  L0Var K;

  M.max_value = 16;
  M.bind_multicore = 1;
  M.align = 16;
  M.prompt_align = 16;

  N.max_value = 16;
  N.bind_multicore = 1;
  N.align = 16;
  N.prompt_align = 256;

  K.max_value = 16;
  K.bind_multicore = 0;
  K.align = 16;
  K.prompt_align = 256;

  L0TileInput input;
  input.l0_vars = new L0Var[3];
  input.l0_vars[0] = M;
  input.l0_vars[1] = N;
  input.l0_vars[2] = K;
  input.size = 3;
  input.core_num = 24;
  uint32_t *best_value = new uint32_t[input.size];
  solver = MockStL0TileSolver(input);
  solver.SetL0A(64 * 1024);
  solver.SetL0B(64 * 1024);
  solver.SetL0C(128 * 1024);
  EXPECT_EQ(solver.Run(), true);
  uint32_t *output = solver.GetOutput();
  EXPECT_NE(output, nullptr);
  EXPECT_EQ(output[0], 16);
  EXPECT_EQ(output[1], 16);
  EXPECT_EQ(output[2], 16);
}

TEST_F(TestL0SolverSt, TEST_CASE_04)
{
  L0Var M;
  L0Var N;
  L0Var K;

  M.max_value = 1;
  M.bind_multicore = 1;
  M.align = 16;
  M.prompt_align = 16;

  N.max_value = 1;
  N.bind_multicore = 1;
  N.align = 16;
  N.prompt_align = 256;

  K.max_value = 1;
  K.bind_multicore = 0;
  K.align = 16;
  K.prompt_align = 256;

  L0TileInput input;
  input.l0_vars = new L0Var[3];
  input.l0_vars[0] = M;
  input.l0_vars[1] = N;
  input.l0_vars[2] = K;
  input.size = 3;
  input.core_num = 24;
  uint32_t *best_value = new uint32_t[input.size];
  solver = MockStL0TileSolver(input);
  solver.SetL0A(64 * 1024);
  solver.SetL0B(64 * 1024);
  solver.SetL0C(128 * 1024);
  EXPECT_EQ(solver.Run(), true);
  uint32_t *output = solver.GetOutput();
  EXPECT_NE(output, nullptr);
  EXPECT_EQ(output[0], 16);
  EXPECT_EQ(output[1], 16);
  EXPECT_EQ(output[2], 16);
}