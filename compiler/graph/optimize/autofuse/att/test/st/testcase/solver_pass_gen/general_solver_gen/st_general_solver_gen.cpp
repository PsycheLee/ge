#include <iostream>
#include "general_solver_gen.h"

using namespace att;

class ST_GENERAL_SOLVER_GEN : public ::testing::Test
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
        expr_relation[x0] = x0;
        solver_ -> SetExprRelation(expr_relation);

        std::map<Expr, uint32_t> const_args;
        const_args[a] = 0;
        solver_ -> SetConstArgs(const_args);

        solver_ -> SetObj(Add(x0, x1));

        std::map<HardwareDef, Expr> buffer_cons;
        buffer_cons[HardwareDef::GM] = Add(x0, x1);
        solver_ -> SetBufferCons(buffer_cons);

        solver_ -> SetCutCons({Sub(Add(x0, x1), a)});

        std::map<Expr, Expr> max_value;
        max_value[x0] = Mul(IntImm(2), a);
        max_value[x1] = Mul(IntImm(2), a);
        solver_ -> SetMaxValue(max_value);

        solver_ -> SetInnestDim({x0});
    }

    void TearDown() override
    {
    }
    GeneralSolverGen* solver_;
};

TEST_F(ST_GENERAL_SOLVER_GEN, test_gen_solver_impl)
{
    std::string codes = solver_ -> GenSolverImpl();
    std::string expect_codes = "";

    expect_codes += "class GeneralSolverCase0 : public GeneralSolver\n";
    expect_codes += "{\n";
    expect_codes += "    public:\n";
    expect_codes += "        GeneralSolverCase0(const SolverConfig& config, const TilingData& tilingData) : GeneralSolver(config) {\n";
    expect_codes += "            a = tilingData.get_a();\n";
    expect_codes += "            GM = tilingData.get_GM();\n";
    expect_codes += "        }\n\n";
    expect_codes += "        void MapVarVal(uint32_t vars[]) override;\n";
    expect_codes += "        double GetObj(uint32_t vars[]) override;\n";
    expect_codes += "        double GetBuffCost(uint32_t vars[]) override;\n";
    expect_codes += "        double GetLeqCost(uint32_t vars[]) override;\n";
    expect_codes += "        bool CheckLocalValid(double leqs[], int32_t idx) override;\n";
    expect_codes += "        void UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[]) override;\n";
    expect_codes += "        void GetResult(int32_t solution_num, uint32_t* solution);\n";
    expect_codes += "    private:\n";
    expect_codes += "        const uint32_t x0_idx = 0;\n";
    expect_codes += "        const uint32_t x1_idx = 1;\n";
    expect_codes += "        uint32_t a;\n";
    expect_codes += "        uint32_t GM;\n";
    expect_codes += "};\n";

    expect_codes += "double GeneralSolverCase0::GetObj(uint32_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    return (x0 + x1);\n";
    expect_codes += "}\n";

    expect_codes += "double GeneralSolverCase0::GetBuffCost(uint32_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    return (min(0, (x0 + x1 - GM)) * min(0, (x0 + x1 - GM)));\n";
    expect_codes += "}\n";

    expect_codes += "double GeneralSolverCase0::GetLeqCost(uint32_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    return ((max(0, (x0 + x1 - GM)) * max(0, (x0 + x1 - GM))) + (max(0, (x0 + x1 - a)) * max(0, (x0 + x1 - a))));\n";
    expect_codes += "}\n";

    expect_codes += "bool GeneralSolverCase0::CheckLocalValid(double leqs[], int32_t idx)\n";
    expect_codes += "{\n";
    expect_codes += "    if (idx == 0) {\n";
    expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_codes += "    } else if (idx == 1) {\n";
    expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_codes += "    }\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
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

    expect_codes += "void GeneralSolverCase0::MapVarVal(uint32_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    std::cout << \"x0 = \" << x0 << std::endl;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::GetResult(int32_t solution_num, uint32_t* solution)\n{\n";
    expect_codes += "    std::cout << \"solution num = \" << solution_num << std::endl;\n";
    expect_codes += "    for (int32_t i = 0; i < solution_num; i++) {\n";
    expect_codes += "        std::cout << \"Top\" << (i + 1) << \":\" << std::endl;\n";
    expect_codes += "        MapVarVal(solution + i * GetVarNum());\n";
    expect_codes += "        std::cout << std::endl;\n";
    expect_codes += "    }\n";
    expect_codes += "}\n\n";

    EXPECT_EQ(codes, expect_codes);
}

TEST_F(ST_GENERAL_SOLVER_GEN, test_gen_solver_invoke)
{
    std::string codes = solver_ -> GenSolverInvoke();
    std::string expect_codes = "";

    expect_codes += "bool GenGeneralSolver(TilingData& tilingData)\n";
    expect_codes += "{\n";

    expect_codes += "    int32_t top_num = 5;\n";
    expect_codes += "    int32_t search_length = 1;\n";
    expect_codes += "    int32_t iterations = 3;\n";
    expect_codes += "    bool get_log = false;\n";
    expect_codes += "    bool simple_ver = false;\n";
    expect_codes += "    double momentum_factor = 0.9;\n";
    expect_codes += "    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};\n";
    expect_codes += "\n";

    expect_codes += "    uint32_t a = tilingData.get_a();\n";
    expect_codes += "    uint32_t GM = tilingData.get_GM();\n";
    expect_codes += "    int32_t num_var = 2;\n";
    expect_codes += "    int32_t num_leq = 2;\n";
    expect_codes += "    uint32_t init_vars[num_var] = {(2 * a), (2 * a)};\n";
    expect_codes += "    uint32_t upper_bound[num_var] = {(2 * a), (2 * a)};\n";
    expect_codes += "    bool update_last[num_var] = {true, false};\n";
    expect_codes += "    int32_t solution_num = 0;\n";
    expect_codes += "    uint32_t* solution = new uint32_t[num_var * top_num];\n";
    expect_codes += "    SolverInput input = {num_var, num_leq, upper_bound, init_vars, update_last};\n\n";

    expect_codes += "    GeneralSolverCase0* solver = new GeneralSolverCase0(cfg, tilingData);\n";
    expect_codes += "    if (solver -> Init(input)) {\n";
    expect_codes += "        if (solver -> Run(solution_num, solution)) {\n";
    expect_codes += "            solver -> GetResult(solution_num, solution);\n";
    expect_codes += "            return true;\n";
    expect_codes += "        }\n";
    expect_codes += "    }\n";
    expect_codes += "    delete solver;\n";
    expect_codes += "    delete[] solution;\n";

    expect_codes += "    return false;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    EXPECT_EQ(codes, expect_codes);
}