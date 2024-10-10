#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "util/base_types_printer.h"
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
    solver = new GeneralSolverGen("Case0", "TilingData");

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
    solver = new GeneralSolverGen("Case0", "TilingData");

    solver->solved_args_.clear();
    solved_args = {x0, x1};
    solver -> SetSolvedArgs(solved_args);
    EXPECT_EQ(solver->solved_args_.size(), 2);

    solver->solved_args_.clear();
    solved_args = {x0, x2};
    solver -> SetSolvedArgs(solved_args);
    EXPECT_EQ(solver->solved_args_.size(), 2);
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_const_args)
{
    GeneralSolverGen *solver;
    std::vector<Expr> args;
    std::map<Expr, uint32_t> const_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    solver = new GeneralSolverGen("Case0", "TilingData");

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
    solver = new GeneralSolverGen("Case0", "TilingData");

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
    solver = new GeneralSolverGen("Case0", "TilingData");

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
    solver = new GeneralSolverGen("Case0", "TilingData");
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
    solver = new GeneralSolverGen("Case0", "TilingData");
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
    Expr gm = Var("hbm_size", true, true);
    Expr capacity = Mul(x0, x1);
    solver = new GeneralSolverGen("Case0", "TilingData");

    buffer_cons[HardwareDef::GM] = capacity;
    search_args = {x0, x1};
    solver -> SetSearchArgs(search_args);
    solver -> SetBufferCons(buffer_cons);

    Expr cons_expr = Sub(capacity, gm);
    
    EXPECT_EQ(solver->buffer_cost_[BaseTypeUtils::DumpHardware(HardwareDef::GM)]->Str(), cons_expr->Str());
    
    EXPECT_EQ(solver->hardware_args_.size(), 1);
    EXPECT_EQ(solver->hardware_args_[0] -> Str(), gm -> Str());
}

TEST_F(UTTEST_GENERAL_SOLVER_GEN_01, test_set_cut_cons)
{
    GeneralSolverGen *solver;
    std::vector<Expr> cut_cons;
    std::vector<Expr> search_args;
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr cons_expr = Sub(Add(x0, x1), IntImm(3));
    solver = new GeneralSolverGen("Case0", "TilingData");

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
    solver = new GeneralSolverGen("Case0", "TilingData");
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
    GeneralSolverGen *solver = new GeneralSolverGen("Case0", "TilingData");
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
    GeneralSolverGen *solver = new GeneralSolverGen("Case0", "TilingData");
    Expr a = Var("a", true, true);
    Expr x0 = Var("x0", true, true);
    solver -> search_args_ = {x0};
    std::vector<Expr> input_args = {a};
    solver -> SetInputArgs(input_args);

    solver -> GenClassDef();
    std::string expect_codes = "";
    expect_codes += "/*\n";
    expect_codes += "用户可以在派生类中重载Run函数,构造自定义的求解算法,即\n";
    expect_codes += "  void bool Run(int32_t &solution_num, uint64_t *solutions) override;\n";
    expect_codes += "其中:\n";
    expect_codes += "  solution_num:int32_t类型的参数,用来输出实际得到的解的个数\n";
    expect_codes += "  solutions:uint64_t类型的数组,指向一块num_var * top_num的内存,算法将可行解放入该空间\n";
    expect_codes += "Run函数可以使用下述函数辅助求解:\n";
    expect_codes += "  bool CheckValid()\n";
    expect_codes += "    用于检测当前解是否为可行解\n";
    expect_codes += "  bool UpdateCurVarVal(uint64_t value, int32_t idx)\n";
    expect_codes += "    将下标为idx的待求解变量改为value,同时更新cons_info_->leqs中的值\n";
    expect_codes += "  bool RecordBestVarVal()\n";
    expect_codes += "    待求解变量的当前值所对应的目标函数寻优\n";
    expect_codes += "Run函数可以使用下述参数辅助求解:\n";
    expect_codes += "  cons_info_->leqs, double类型的数组, 用于记录不等式约束的函数值, 其下标含义如下:\n";
    expect_codes += "  var_info_->cur_vars, uint64_t类型的数组, 用于记录待求解变量的当前值, 其下标含义如下:\n";
    expect_codes += "  var_info_->upper_bound, uint64_t类型的数组, 用于记录待求解变量的上界\n";
    expect_codes += "  var_info_->lower_bound, uint64_t类型的数组, 用于记录待求解变量的下界\n";
    expect_codes += "*/\n";
    expect_codes += "class GeneralSolverCase0 : public GeneralSolver\n";
    expect_codes += "{\n";
    expect_codes += "    public:\n";
    expect_codes += "        explicit GeneralSolverCase0(SolverConfig& config, TilingData& tiling_data) : GeneralSolver(config) {\n";
    expect_codes += "            a = tiling_data.get_a();\n";
    expect_codes += "        }\n\n";
    expect_codes += "        double GetObj(uint64_t* vars) override;\n";
    expect_codes += "        double GetSmoothObj(uint64_t* vars) override;\n";
    expect_codes += "        double GetBuffCost(uint64_t* vars) override;\n";
    expect_codes += "        bool CheckLocalValid(double* leqs, int32_t idx) override;\n";
    expect_codes += "        void DisplayVarVal(uint64_t* vars) override;\n";
    expect_codes += "        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;\n";
    expect_codes += "        double GetBuffDiff(uint64_t* vars, double* weight) override;\n";
    expect_codes += "        double GetLeqDiff(uint64_t* vars, double* weight) override;\n";
    expect_codes += "        void MapVarVal(uint64_t* vars, TilingData& tiling_data);\n";
    expect_codes += "        void GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data);\n";
    expect_codes += "    private:\n";
    expect_codes += "        const uint64_t x0_idx = 0;\n";
    expect_codes += "        uint64_t a;\n";
    expect_codes += "};\n";
    EXPECT_EQ(solver -> implCodes_, expect_codes);
}

