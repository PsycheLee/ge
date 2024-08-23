#include <gtest/gtest.h>
#include <iostream>
#include "solver.h"

class TilingCaseUT1Solver : public GeneralSolver
{
public:
    TilingCaseUT1Solver(const SolverConfig &config) : GeneralSolver(config) {}
    void MapVarVal(uint64_t vars[]) override{
        return;
    }
    double GetObj(uint64_t vars[]) override{
        return 0;
    }
    double GetBuffCost(uint64_t vars[]) override{
        return 0;
    }
    double GetLeqCost(uint64_t vars[]) override{
        return 0;
    }
    bool CheckLocalValid(double leqs[], int32_t idx) override{
        return true;
    }
    void UpdateLeqs(uint64_t vars[], int32_t idx, double leqs[]) override {
    double d_x = static_cast<double>(vars[0]);
    if (idx == -1 || idx == 0)
    {
        if (d_x >= left_edge && d_x <= right_edge) {
            leqs[0] = -1;
        } else {
            leqs[0] = 1;
        }
    }
    }
    int32_t left_edge = 1;
    int32_t right_edge = 5;
};

class UTTEST_GENERAL_SOLVER : public ::testing::Test{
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
        uint64_t top_num = 1;
        uint64_t search_length = 1;
        uint64_t iterations = 500;
        bool simple_ver = false;
        bool get_log = false;
        double momentum_factor = 0.9;
        SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};
        solver_ = new TilingCaseUT1Solver(cfg);
        uint64_t init_vars[1] = {20};
        uint64_t upper_bound[1] = {20};
        bool update_last[1] = {false};
        SolverInput input = {1, 1, upper_bound, init_vars, update_last};
        solver_->Init(input);
        solver_->Initialize(0);
    }
    void TearDown() override
    {
    }
    TilingCaseUT1Solver *solver_;
};

TEST_F(UTTEST_GENERAL_SOLVER, test_SetVarInfo){
    SolverInput input1, input2;
    input1.var_num = 10;
    input1.cur_vars = new uint64_t(1);
    input1.upper_bound = new uint64_t(10);
    input2.var_num = -10;
    bool res1, res2;
    res1 = solver_ -> SetVarInfo(input1);
    res2 = solver_ -> SetVarInfo(input2);
    EXPECT_EQ(res1, true);
    EXPECT_EQ(res2, false);
    solver_ -> SetVarInfo(input1);
    EXPECT_EQ(solver_ -> var_info_ -> var_num, 10);
}

TEST_F(UTTEST_GENERAL_SOLVER, test_SetConsInfo){
    bool res1, res2;
    res1 = solver_ -> SetConsInfo(10);
    EXPECT_EQ(res1, true);
    EXPECT_EQ(solver_ -> cons_info_ -> leq_num, 10);
    res2 = solver_ -> SetConsInfo(-10);
    EXPECT_EQ(res2, false);    
}

TEST_F(UTTEST_GENERAL_SOLVER, test_SetMomentum){
    bool res1, res2;
    res1 = solver_ -> SetMomentum(10);
    EXPECT_EQ(res1, true);
    res2 = solver_ -> SetMomentum(-10);
    EXPECT_EQ(res2, false);
}

TEST_F(UTTEST_GENERAL_SOLVER, test_SetResult){
    bool res1, res2;
    Result result;
    res1 = result.SetResult(10, 5);
    EXPECT_EQ(res1, true);
    EXPECT_EQ(result.top_n_, 10);
    EXPECT_EQ(result.var_num_, 5);
    res2 = result.SetResult(-10, 5);
    EXPECT_EQ(res2, false);
}

TEST_F(UTTEST_GENERAL_SOLVER, test_SetSolverInput){
    SolverInput input;
    input.var_num = -10;
    EXPECT_EQ(solver_ -> SetSolverInput(input), false);
    input.var_num = 10;
    input.leq_num = 10;
    input.cur_vars = new uint64_t(1);
    input.upper_bound = new uint64_t(10);
    bool res1 = solver_ -> SetVarInfo(input) && solver_ -> SetConsInfo(input.leq_num) && solver_ -> SetMomentum(input.var_num);
    EXPECT_EQ(res1, true);
    input.leq_num = -10;
    bool res2 = solver_ -> SetVarInfo(input) && solver_ -> SetConsInfo(input.leq_num) && solver_ -> SetMomentum(input.var_num);
    EXPECT_EQ(res2,false);
}

TEST_F(UTTEST_GENERAL_SOLVER, test_SearchVars){
    VisitedNode visited(5);
    solver_ -> visited_node_ = &visited;
    uint64_t vars[5] = {0,1,2,2,4};
    bool res = solver_ -> SearchVars(vars);
    EXPECT_EQ(res, false);
}

TEST_F(UTTEST_GENERAL_SOLVER, test_UpdateCurVarVal){
    bool res;
    res = solver_ -> UpdateCurVarVal(0, 3);
    EXPECT_EQ(res, false);
    res = solver_ -> UpdateCurVarVal(2, 0);
    EXPECT_EQ(res, true);
    EXPECT_EQ(solver_ -> var_info_ ->cur_vars[0], 2);
    // EXPECT_EQ(solver_ -> cons_info_ -> leqs[0], -1);
}