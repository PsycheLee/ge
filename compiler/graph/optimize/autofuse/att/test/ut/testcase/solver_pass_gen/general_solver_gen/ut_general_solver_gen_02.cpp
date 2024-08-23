#include "gtest/gtest.h"
#include "base/base_expr.h"
#ifdef RUN_TEST
#define private public
#include "generator/solver_pass_gen/general_solver/general_solver_gen.h"
#endif

using namespace att;

class UTTEST_GENERAL_SOLVER_GEN_02 : public ::testing::Test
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
        Expr x0 = Var("x0", true, true);
        Expr x1 = Var("x1", true, true);
        Expr a = Var("a", true, true);

        solver_ = new GeneralSolverGen("Case0");
        solver_ -> SetSearchArgs({x0, x1});

        std::map<Expr, Expr> expr_relation;
        std::map<Expr, Expr> vars_relation;
        expr_relation[x0] = x0;
        vars_relation[x0] = x0;
        vars_relation[x1] = x1;
        solver_ -> SetExprRelation(expr_relation, vars_relation);

        std::map<Expr, uint32_t> const_args;
        const_args[a] = 0;
        solver_ -> SetConstArgs(const_args);

        solver_ -> SetObj(Add(x0, x1));

        std::map<HardwareDef, Expr> buffer_cons;
        buffer_cons[HardwareDef::GM] = Add(x0, x1);
        solver_ -> SetBufferCons(buffer_cons);

        solver_ -> SetCutCons({Sub(Add(x0, x1), a)});

        std::map<Expr, Expr> max_value;
        std::map<Expr, Expr> min_value;
        max_value[x0] = Mul(IntImm(2), a);
        max_value[x1] = Mul(IntImm(2), a);
        min_value[x0] = IntImm(1);
        min_value[x1] = IntImm(1);
        solver_ -> SetMaxValue(max_value);
        solver_ -> SetMinValue(min_value);

        solver_ -> SetInnestDim({x0});
    }

    void TearDown() override
    {
    }
    GeneralSolverGen* solver_;
};

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_gen_get_func)
{
    std::string expect_codes;
    std::string indent = "    ";

    solver_ -> implCodes_ = "";
    solver_ -> GenGetFunc(FuncType::OBJ);
    expect_codes = "double GeneralSolverCase0::GetObj(uint64_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += solver_ -> GetDoubleVars(indent);
    expect_codes += "    return (x0 + x1);\n";
    expect_codes += "}\n";
    EXPECT_EQ(solver_ -> implCodes_, expect_codes);

    solver_ -> implCodes_ = "";
    solver_ -> GenGetFunc(FuncType::BUFFER);
    expect_codes = "double GeneralSolverCase0::GetBuffCost(uint64_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += solver_ -> GetDoubleVars(indent);
    expect_codes += "    return (Min(0, (x0 + x1 - GM)) * Min(0, (x0 + x1 - GM)));\n";
    expect_codes += "}\n";
    EXPECT_EQ(solver_ -> implCodes_, expect_codes);

    solver_ -> implCodes_ = "";
    solver_ -> GenGetFunc(FuncType::LEQ);
    expect_codes = "double GeneralSolverCase0::GetLeqCost(uint64_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += solver_ -> GetDoubleVars(indent);
    expect_codes += "    return ((Max(0, (x0 + x1 - GM)) * Max(0, (x0 + x1 - GM))) + (Max(0, (x0 + x1 - a)) * Max(0, (x0 + x1 - a))));\n";
    expect_codes += "}\n";
    EXPECT_EQ(solver_ -> implCodes_, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_get_leq_info)
{
    std::string local_valid_func;
    std::string update_func;
    std::string expect_valid_func = "";
    std::string expect_update_func = "";

    expect_valid_func += "    if (idx == 0) {\n";
    expect_valid_func += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_update_func += "    if (idx == 0) {\n";
    expect_update_func += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_update_func += "        leqs[1] = (x0 + x1 - a);\n";
    solver_ -> GetLeqInfo(0, local_valid_func, update_func);
    EXPECT_EQ(local_valid_func, expect_valid_func);
    EXPECT_EQ(update_func, expect_update_func);

    expect_valid_func += "    } else if (idx == 1) {\n";
    expect_valid_func += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_update_func += "    } else if (idx == 1) {\n";
    expect_update_func += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_update_func += "        leqs[1] = (x0 + x1 - a);\n";
    solver_ -> GetLeqInfo(1, local_valid_func, update_func);
    EXPECT_EQ(local_valid_func, expect_valid_func);
    EXPECT_EQ(update_func, expect_update_func);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_gen_leq_info)
{
    std::string expect_codes = "";
    std::string indent = "    ";

    expect_codes += "bool GeneralSolverCase0::CheckLocalValid(double leqs[], int32_t idx)\n";
    expect_codes += "{\n";
    expect_codes += "    if (idx == 0) {\n";
    expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_codes += "    } else if (idx == 1) {\n";
    expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_codes += "    }\n";
    expect_codes += "    return true;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::UpdateLeqs(uint64_t vars[], int32_t idx, double leqs[])\n";
    expect_codes += "{\n";
    expect_codes += solver_ -> GetDoubleVars(indent);
    expect_codes += "    if (idx == 0) {\n";
    expect_codes += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
    expect_codes += "    } else if (idx == 1) {\n";
    expect_codes += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
    expect_codes += "    } else if (idx == -1) {\n";
    expect_codes += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
    expect_codes += "    }\n";
    expect_codes += "}\n";
    expect_codes += "\n";
    
    solver_ -> GenLeqInfo();
    EXPECT_EQ(solver_ -> implCodes_, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_map_varval)
{
    std::string expect_codes = "";
    std::string indent = "    ";

    expect_codes += "void GeneralSolverCase0::MapVarVal(uint64_t* vars, TilingData& tiling_data)\n";
    expect_codes += "{\n";
    expect_codes += solver_ -> GetDoubleVars(indent);
    expect_codes += "    tiling_data.set_x0(x0);\n";
    expect_codes += "}\n";
    expect_codes += "\n";
    
    solver_ -> GenMapVarVal();
    EXPECT_EQ(solver_ -> implCodes_, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_gen_get_result)
{
    std::string expect_codes = "";

    expect_codes += "void GeneralSolverCase0::GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data)\n{\n";
    expect_codes += "    if (solution_num > 0) {\n";
    expect_codes += "        MapVarVal(solution, tiling_data);\n";
    expect_codes += "    }\n";
    expect_codes += "}\n\n";
    std::cout << expect_codes << std::endl;
    solver_ -> GenGetResult();
    EXPECT_EQ(solver_ -> implCodes_, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_create_input)
{
    std::string expect_codes = "";

    expect_codes += "    uint64_t GM = tiling_data.get_GM();\n";
    expect_codes += "    int32_t num_var = 2;\n";
    expect_codes += "    int32_t num_leq = 2;\n";
    expect_codes += "    uint64_t init_vars[num_var] = {static_cast<uint64_t>((2 * a)), static_cast<uint64_t>((2 * a))};\n";
    expect_codes += "    uint64_t upper_bound[num_var] = {static_cast<uint64_t>((2 * a)), static_cast<uint64_t>((2 * a))};\n";
    expect_codes += "    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};\n";
    expect_codes += "    bool update_last[num_var] = {true, false};\n";
    expect_codes += "    int32_t solution_num = 0;\n";
    expect_codes += "    uint64_t* solution = new uint64_t[num_var * top_num];\n";
    expect_codes += "    SolverInput input = {num_var, num_leq, upper_bound, lower_bound, init_vars, update_last};\n\n";
    
    solver_ -> CreateInput();
    EXPECT_EQ(solver_ -> invokeCodes_, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_run_solver)
{
    std::string expect_codes = "";

    expect_codes += "    GeneralSolverCase0* solver = new GeneralSolverCase0(cfg, tiling_data);\n";
    expect_codes += "    if (solver != nullptr) {\n";
    expect_codes += "        if (solver -> Init(input)) {\n";
    expect_codes += "            if (solver -> Run(solution_num, solution)) {\n";
    expect_codes += "                solver -> GetResult(solution_num, solution, tiling_data);\n";
    expect_codes += "                delete solver;\n";
    expect_codes += "                delete[] solution;\n";
    expect_codes += "                return true;\n";
    expect_codes += "            }\n";
    expect_codes += "        }\n";
    expect_codes += "    }\n";
    expect_codes += "    delete solver;\n";
    expect_codes += "    delete[] solution;\n";

    solver_ -> RunSolver();
    EXPECT_EQ(solver_ -> invokeCodes_, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_02, test_create_config)
{
    std::string expect_codes = "";

    expect_codes += "    uint64_t top_num = 5;\n";
    expect_codes += "    uint64_t search_length = 1;\n";
    expect_codes += "    uint64_t iterations = 3;\n";
    expect_codes += "    bool get_log = false;\n";
    expect_codes += "    bool simple_ver = false;\n";
    expect_codes += "    double momentum_factor = 0.9;\n";
    
    expect_codes += "    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};\n";
    expect_codes += "\n";

    solver_ -> CreateConfig();
    EXPECT_EQ(solver_ -> invokeCodes_, expect_codes);
}