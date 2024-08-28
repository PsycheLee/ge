#include "gtest/gtest.h"
#include "base/base_expr.h"
#ifdef RUN_TEST
#define private public
#include "generator/solver_pass_gen/general_solver/general_solver_gen.h"
#endif

using namespace att;

class UTTEST_GENERAL_SOLVER_GEN_01 : public ::testing::Test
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
    }

    void TearDown() override
    {
    }
};

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_search_args)
{
    GeneralSolverGen *solver;
    std::vector<Expr> search_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    solver = new GeneralSolverGen("Case0");

    search_args = {x0};
    solver->search_args_.clear();
    solver -> SetSearchArgs(search_args);
    EXPECT_EQ(solver->search_args_.size(), 1);
    EXPECT_EQ(solver->search_args_, search_args);

    search_args = {x0, x1};
    solver->search_args_.clear();
    solver -> SetSearchArgs(search_args);
    EXPECT_EQ(solver->search_args_.size(), 2);
    EXPECT_EQ(solver->search_args_, search_args);

    search_args = {x0, x1, x2};
    solver->search_args_.clear();
    solver -> SetSearchArgs(search_args);
    EXPECT_EQ(solver->search_args_.size(), 3);
    EXPECT_EQ(solver->search_args_, search_args);
}


TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_solved_args)
{
    GeneralSolverGen *solver;
    std::vector<Expr> solved_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    solver = new GeneralSolverGen("Case0");

    solver->input_args_.clear();
    solved_args = {x0, x1};
    solver -> SetSolvedArgs(solved_args);
    EXPECT_EQ(solver->input_args_.size(), 2);
    EXPECT_EQ(solver->input_args_, solved_args);

    solver->input_args_.clear();
    solved_args = {x0, x2};
    solver -> SetSolvedArgs(solved_args);
    EXPECT_EQ(solver->input_args_.size(), 2);
    EXPECT_EQ(solver->input_args_, solved_args);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_const_args)
{
    GeneralSolverGen *solver;
    std::vector<Expr> args;
    std::map<Expr, uint32_t> const_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    solver = new GeneralSolverGen("Case0");

    const_args.clear();
    solver->const_args_.clear();
    const_args[x0] = 1;
    solver -> SetConstArgs(const_args);
    EXPECT_EQ(solver->const_args_[x0], 1);

    const_args.clear();
    solver->const_args_.clear();
    const_args[x1] = 2;
    solver -> SetConstArgs(const_args);
    EXPECT_EQ(solver->const_args_[x1], 2);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_obj)
{
    GeneralSolverGen *solver;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    std::map<PipeType, Expr> obj;
    obj[PipeType::AIC_MTE1] = Add(x0, x1);
    solver = new GeneralSolverGen("Case0");

    solver -> SetObj(obj);
    EXPECT_EQ(solver->obj_["AIC_MTE1"]->Str(), obj[PipeType::AIC_MTE1]->Str());
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_value)
{
    GeneralSolverGen *solver;
    std::map<Expr, Expr> max_value;
    std::map<Expr, Expr> min_value;
    std::map<Expr, Expr> init_value;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    Expr res = Mul(x1, x2);
    Expr val = IntImm(1);
    solver = new GeneralSolverGen("Case0");

    max_value[x0] = res;
    min_value[x0] = val;
    solver -> SetMaxValue(max_value);
    solver -> SetMinValue(min_value);
    EXPECT_EQ(solver->max_value_[x0], res);
    EXPECT_EQ(solver->min_value_[x0], val);

    init_value[x0] = res;
    solver -> SetInitValue(init_value);
    EXPECT_EQ(solver->init_value_[x0], res);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_fix_var)
{
    GeneralSolverGen *solver;
    solver = new GeneralSolverGen("Case0");
    std::vector<Expr> search_args;
    Expr x0 = Var("x0", true, true);
    search_args = {x0};
    solver -> SetSearchArgs(search_args);
    solver -> FixVar(0, 2);
    EXPECT_EQ(solver->fixed_args_[0], 2);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_fix_range)
{
    GeneralSolverGen *solver;
    solver = new GeneralSolverGen("Case0");
    std::vector<Expr> search_args;
    Expr x0 = Var("x0", true, true);
    search_args = {x0};
    solver -> SetSearchArgs(search_args);
    solver -> FixRange(0, 1, 5);
    EXPECT_EQ(solver->max_value_[x0]->Str(), std::to_string(5));
    EXPECT_EQ(solver->min_value_[x0]->Str(), std::to_string(1));
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_buff_cons)
{
    GeneralSolverGen *solver;
    std::map<HardwareDef, Expr> buffer_cons;
    std::vector<Expr> search_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr gm = Var("GM", true, true);
    Expr capacity = Mul(x0, x1);
    solver = new GeneralSolverGen("Case0");

    buffer_cons[HardwareDef::GM] = capacity;
    search_args = {x0, x1};
    solver -> SetSearchArgs(search_args);
    solver -> SetBufferCons(buffer_cons);

    Expr cons_expr = Sub(capacity, gm);
    
    EXPECT_EQ(solver->buffer_cost_["GM_cost"]->Str(), cons_expr->Str());
    EXPECT_EQ(solver->leq_cost_["GM_cost"]->Str(), cons_expr->Str());
    
    EXPECT_EQ(solver->input_args_.size(), 1);
    EXPECT_EQ(solver->input_args_[0] -> Str(), gm -> Str());
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_cut_cons)
{
    GeneralSolverGen *solver;
    std::vector<Expr> cut_cons;
    std::vector<Expr> search_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr cons_expr = Sub(Add(x0, x1), IntImm(3));
    solver = new GeneralSolverGen("Case0");

    cut_cons = {cons_expr};
    search_args = {x0, x1};
    solver -> SetSearchArgs(search_args);
    solver -> SetCutCons(cut_cons);
    
    EXPECT_EQ(solver->leq_cost_["leq1_cost"]->Str(), cons_expr->Str());
    EXPECT_EQ(solver->leqs_, cut_cons);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_expr_relation)
{
    GeneralSolverGen *solver;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    solver = new GeneralSolverGen("Case0");
    std::vector<Expr> search_args;
    std::vector<Expr> innest_dim;
    std::vector<bool> res;

    search_args = {x0, x1, x2};
    innest_dim = {x1};
    solver->innest_dim_.clear();
    solver->search_args_.clear();
    solver -> SetSearchArgs(search_args);
    solver -> SetInnestDim(innest_dim);
    res = {false, true, false};
    EXPECT_EQ(solver->innest_dim_, res);

    search_args = {x0, x1};
    innest_dim = {};
    solver->innest_dim_.clear();
    solver->search_args_.clear();
    solver -> SetSearchArgs(search_args);
    solver -> SetInnestDim(innest_dim);
    res = {false, false};
    EXPECT_EQ(solver->innest_dim_, res);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_get_double_vars)
{
    GeneralSolverGen *solver = new GeneralSolverGen("Case0");
    Expr x0 = Var("x0", true, true);
    std::vector<Expr> search_args = {x0};
    solver -> SetSearchArgs(search_args);
    std::string codes;
    std::string indent;

    indent = "    ";
    codes = solver -> GetDoubleVars(indent);
    std::string expect_codes = indent + "double x0 = static_cast<double>(vars[x0_idx]);\n";
    EXPECT_EQ(codes, expect_codes);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_gen_class_def)
{
    GeneralSolverGen *solver = new GeneralSolverGen("Case0");
    Expr a = Var("a", true, true);
    Expr x0 = Var("x0", true, true);
    solver -> search_args_ = {x0};
    solver -> input_args_ = {a};

    solver -> GenClassDef();
    std::string expect_codes = "";
    expect_codes += "class GeneralSolverCase0 : public GeneralSolver\n";
    expect_codes += "{\n";
    expect_codes += "    public:\n";
    expect_codes += "        explicit GeneralSolverCase0(const SolverConfig& config, const TilingData& tiling_data) : GeneralSolver(config) {\n";
    expect_codes += "            a = tiling_data.get_a();\n";
    expect_codes += "        }\n\n";
    expect_codes += "        void DisplayVarVal(uint64_t* vars) override;\n";
    expect_codes += "        double GetObj(uint64_t* vars) override;\n";
    expect_codes += "        double GetBuffCost(uint64_t* vars) override;\n";
    expect_codes += "        double GetLeqCost(uint64_t* vars) override;\n";
    expect_codes += "        bool CheckLocalValid(double* leqs, int32_t idx) override;\n";
    expect_codes += "        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;\n";
    expect_codes += "        void MapVarVal(uint64_t* vars, TilingData& tiling_data);\n";
    expect_codes += "        void GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data);\n";
    expect_codes += "    private:\n";
    expect_codes += "        const uint64_t x0_idx = 0;\n";
    expect_codes += "        uint64_t a;\n";
    expect_codes += "};\n";
    EXPECT_EQ(solver -> implCodes_, expect_codes);
}

