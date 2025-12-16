#include "gtest/gtest.h"
#include "general_solver.h"
#include "generator/solver_pass/general_solver_code.h"

class ATT_TEST_GENERAL_SOLVER_GENERATOR_01 : public ::testing::Test
{
public:
    static void TearDownTestCase()
    {
        std::cout << "Test end." << std::endl;
    }
    static void SetUpTestCase()
    {
        std::cout << "Test begin." << std::endl;
    }
    void SetUp() override
    {
        // Code here will be called immediately after the constructor (right
        // before each test).
    }

    void TearDown() override
    {
        // Code here will be called immediately after each test (right
        // before the destructor).
    }
};

TEST_F(ATT_TEST_GENERAL_SOLVER_GENERATOR_01, test_code_generator)
{
    // to check
    EXPECT_FALSE(att::GetGeneralSolver().empty());
}