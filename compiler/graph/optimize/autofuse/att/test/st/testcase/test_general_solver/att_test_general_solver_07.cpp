#include <iostream>
#include "solver.h"

const uint32_t all = -1;
const uint32_t x = 0;
const uint32_t leq0 = 0;
const uint32_t two = 2;
const uint32_t four = 4;
const uint32_t ten = 10;

struct Params
{
    uint32_t a;
};

class TilingCase7Solver : public GeneralSolver
{
public:
    TilingCase7Solver(const SolverConfig &config, const Params &params) : GeneralSolver(config), a(params.a) {}

    void MapVarVal(uint32_t vars[]) override;
    double GetObj(uint32_t vars[]) override;
    double GetBuffCost(uint32_t vars[]) override;
    double GetLeqCost(uint32_t vars[]) override;
    bool CheckLocalValid(double leqs[], int32_t idx) override;
    void UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[]) override;

    std::vector<std::vector<uint32_t>> GetResult(int32_t solution_num, uint32_t *solution)
    {
        int32_t idx;
        std::vector<uint32_t> res;
        std::vector<std::vector<uint32_t>> result;
        for (int32_t i = 0; i < solution_num; i++)
        {
            res.clear();
            for (int32_t j = 0; j < GetVarNum(); j++)
            {
                res.emplace_back(*(solution + i * GetVarNum() + j));
            }
            result.emplace_back(res);
        }
        return result;
    }

private:
    uint32_t a;
};

double TilingCase7Solver::GetObj(uint32_t vars[])
{
    double d_x = static_cast<double>(vars[x]);
    if (vars[x] <= a + two)
    {
        return d_x;
    }
    else if (vars[x] <= two * a + two)
    {
        return -d_x + two * a + four;
    }
    else
    {
        return d_x - two * a;
    }
}

double TilingCase7Solver::GetBuffCost(uint32_t vars[])
{
    return 0;
}

double TilingCase7Solver::GetLeqCost(uint32_t vars[])
{
    double d_x = static_cast<double>(vars[x]);
    return SMAX(d_x - ten, 0) * SMAX(d_x - ten, 0);
}

bool TilingCase7Solver::CheckLocalValid(double leqs[], int32_t idx)
{
    if (idx == x)
    {
        return leqs[leq0] <= 0;
    }
    return false;
}

void TilingCase7Solver::UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[])
{
    double d_x = static_cast<double>(vars[x]);
    if (idx == all)
    {
        leqs[leq0] = d_x - ten;
    }
    else if (idx == 0)
    {
        leqs[leq0] = d_x - ten;
    }
}

void TilingCase7Solver::MapVarVal(uint32_t vars[])
{
    std::cout << "a0 = " << vars[0] << std::endl;
}

class ATT_TEST_GENERAL_SOLVER_07 : public ::testing::Test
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

std::vector<std::vector<uint32_t>> TestSearchLength(uint32_t a, int32_t search_length)
{
    int32_t top_num = 1;
    int32_t iterations = 500;
    bool simple_ver = true;
    bool get_log = false;
    double momentum_factor = 0.9;

    int32_t num_var = 1;
    int32_t num_leq = 1;
    uint32_t init_vars[num_var] = {15};
    uint32_t upper_bound[num_var] = {15};
    bool update_last[num_var] = {false};

    std::vector<std::vector<uint32_t>> result;
    int32_t solution_num = 0;
    uint32_t *solution = new uint32_t[num_var * top_num];

    SolverInput input = {num_var, num_leq, upper_bound, init_vars, update_last};
    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};

    Params params = {a};

    TilingCase7Solver *solver = new TilingCase7Solver(cfg, params);

    if (solver->Init(input))
    {
        if (solver->Run(solution_num, solution))
        {
            result = solver->GetResult(solution_num, solution);
        }
    }

    delete solver;
    delete[] solution;
    return result;
}

TEST_F(ATT_TEST_GENERAL_SOLVER_07, test_search_length)
{
    std::vector<std::vector<uint32_t>> expect_result1;
    std::vector<std::vector<uint32_t>> expect_result2;

    expect_result1 = {{1}};
    expect_result2 = {{6}};
    EXPECT_EQ(TestSearchLength(2, 5), expect_result1);
    EXPECT_EQ(TestSearchLength(2, 1), expect_result2);
}