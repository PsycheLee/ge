#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "generator/solver_pass_gen/general_solver/general_solver_gen.h"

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
        Expr x2 = Var("x2", true, true);
        Expr x3 = Var("x3", true, true);
        Expr a = Var("a", true, true);

        solver_ = new GeneralSolverGen("Case0");
        solver_ -> SetSearchArgs({x0, x1, x3});

        std::map<Expr, Expr> expr_relation;
        std::map<Expr, Expr> vars_relation;
        vars_relation[x0] = x0;
        vars_relation[x1] = x1;
        solver_ -> SetExprRelation(expr_relation, vars_relation);

        std::map<Expr, uint32_t> const_args;
        const_args[a] = 0;
        solver_ -> SetConstArgs(const_args);
        solver_ -> SetSolvedArgs({x2});

        std::map<PipeType, Expr> obj;
        obj[PipeType::AIC_MTE1] = Add(x0, x1);
        solver_ -> SetObj(obj);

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
        solver_ -> FixVar(2, 1);
        solver_ -> FixRange(0, 1, 5);
    }

    void TearDown() override
    {
    }
    GeneralSolverGen* solver_;
};

TEST_F(ST_GENERAL_SOLVER_GEN, test_gen_solver_impl)
{
    
    #include<iostream>
    std::string codes = solver_ -> GenSolverImpl();
    std::string expect_codes = "";

    expect_codes += "class GeneralSolverCase0 : public GeneralSolver\n";
    expect_codes += "{\n";
    expect_codes += "    public:\n";
    expect_codes += "        explicit GeneralSolverCase0(const SolverConfig& config, const TilingData& tiling_data) : GeneralSolver(config) {\n";
    expect_codes += "            x2 = tiling_data.get_x2();\n";
    expect_codes += "            GM = tiling_data.get_GM();\n";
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
    expect_codes += "        const uint64_t x1_idx = 1;\n";
    expect_codes += "        uint64_t x3{1};\n";
    expect_codes += "        uint64_t a{0};\n";
    expect_codes += "        uint64_t x2;\n";
    expect_codes += "        uint64_t GM;\n";
    expect_codes += "};\n";

    expect_codes += "/*\n";
    expect_codes += "函数名:GetObj(重要函数)\n";
    expect_codes += "功能描述:\n";
    expect_codes += "  根据待求解变量值输出目标函数的罚函数(sigma(max(0, leq)^2))\n";
    expect_codes += "输入参数:\n";
    expect_codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    expect_codes += "*/\n";
    expect_codes += "double GeneralSolverCase0::GetObj(uint64_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    double AIC_MTE1 = (x0 + x1);\n";
    expect_codes += "    return AIC_MTE1;\n";
    expect_codes += "}\n";

    expect_codes += "/*\n";
    expect_codes += "函数名:GetBuffCost(重要函数)\n";
    expect_codes += "功能描述:\n";
    expect_codes += "  根据待求解变量值输出缓存占用信息的罚函数(sigma(min(0, occupy-buff)^2))\n";
    expect_codes += "输入参数:\n";
    expect_codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    expect_codes += "*/\n";
    expect_codes += "double GeneralSolverCase0::GetBuffCost(uint64_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    double GM_cost = (x0 + x1 - GM);\n";
    expect_codes += "    return (Min(0, GM_cost) * Min(0, GM_cost));\n";
    expect_codes += "}\n";

    expect_codes += "/*\n";
    expect_codes += "函数名:GetLeqCost(重要函数)\n";
    expect_codes += "功能描述:\n";
    expect_codes += "  根据待求解变量值输出不等式约束的罚函数(sigma(max(0, leq)^2))\n";
    expect_codes += "输入参数:\n";
    expect_codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    expect_codes += "*/\n";
    expect_codes += "double GeneralSolverCase0::GetLeqCost(uint64_t vars[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    double GM_cost = (x0 + x1 - GM);\n";
    expect_codes += "    double leq1_cost = (x0 + x1 - a);\n";
    expect_codes += "    return ((Max(0, GM_cost) * Max(0, GM_cost)) + (Max(0, leq1_cost) * Max(0, leq1_cost)));\n";
    expect_codes += "}\n";

    expect_codes += "bool GeneralSolverCase0::CheckLocalValid(double leqs[], int32_t idx)\n";
    expect_codes += "{\n";
    expect_codes += "    if (idx == x0_idx) {\n";
    expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_codes += "    } else if (idx == x1_idx) {\n";
    expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
    expect_codes += "    }\n";
    expect_codes += "    return true;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::UpdateLeqs(uint64_t vars[], int32_t idx, double leqs[])\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    if (idx == x0_idx) {\n";
    expect_codes += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
    expect_codes += "    } else if (idx == x1_idx) {\n";
    expect_codes += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
    expect_codes += "    } else if (idx == -1) {\n";
    expect_codes += "        leqs[0] = (x0 + x1 - GM);\n";
    expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
    expect_codes += "    }\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::DisplayVarVal(uint64_t* vars)\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    std::cout << \"x3 = \" << 1 << std::endl;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::MapVarVal(uint64_t* vars, TilingData& tiling_data)\n";
    expect_codes += "{\n";
    expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
    expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
    expect_codes += "    tiling_data.set_x3(1);\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    expect_codes += "void GeneralSolverCase0::GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data)\n{\n";
    expect_codes += "    if (solution_num > 0) {\n";
    expect_codes += "        MapVarVal(solution, tiling_data);\n";
    expect_codes += "    }\n";
    expect_codes += "}\n\n";

    expect_codes += "bool GenCase0GeneralSolver(TilingData& tiling_data)\n";
    expect_codes += "{\n";

    expect_codes += "    /*\n";
    expect_codes += "    (可修改变量)\n";
    expect_codes += "    SolverConfig:用于控制通用求解器求解质量的超参数\n";
    expect_codes += "      top_num:保留目标函数最优的前top_num个解,用户可以打印这些解并从中选取较优项(默认值为5)\n";
    expect_codes += "      search_length:在可行域内执行局部搜索的搜索范围,当搜索范围内存在更优的解时会将该解视为候选\n";
    expect_codes += "        搜索范围越大,越有可能获取更优的解,但求解耗时更长(默认值为1)\n";
    expect_codes += "      iterations:启发式求解算法的迭代轮次上限,算法最多执行iterations次,并在满足早停逻辑时提前退出\n";
    expect_codes += "        在不满足早停逻辑的前提下,设置更大的iterations算法有机会取得更好的解,但求解耗时更长(默认值为500)\n";
    expect_codes += "      get_log:在每轮循环时输出tiling_data当前状态信息\n";
    expect_codes += "      simple_ver:用户可以选择使用的求解器版本(高效率版/高性能版)\n";
    expect_codes += "        高效率版采用二分搜索逻辑搜索更优解,变量求解顺序相对简单\n";
    expect_codes += "        高性能版会检查搜索范围内所有的可行解,同时采用更精细的变量求解顺序\n";
    expect_codes += "        高性能版的耗时相对更长,但是可能取到比高效率版更优的解(默认采用高效率版)\n";
    expect_codes += "      momentum_factor:更新变量信息时所采用的动量因子\n";
    expect_codes += "        在选取变量时,变量的动量值为momentum * momentum_factor + update_value * (1 - momentum_factor)\n";
    expect_codes += "        动量因子越大,求解器越可能反复选取同一个变量进行更新(默认值为0.9)\n";
    expect_codes += "    */\n";
    expect_codes += "    SolverConfig cfg;\n";
    expect_codes += "    cfg.top_num = 5;\n";
    expect_codes += "    cfg.search_length = 1;\n";
    expect_codes += "    cfg.iterations = 3;\n";
    expect_codes += "    cfg.get_log = false;\n";
    expect_codes += "    cfg.simple_ver = false;\n";
    expect_codes += "    cfg.momentum_factor = 0.9;\n";
    expect_codes += "\n";

    expect_codes += "    // 以下参数若未注明是可修改参数,则不建议修改\n";
    expect_codes += "    uint64_t x2 = tiling_data.get_x2();\n";
    expect_codes += "    uint64_t GM = tiling_data.get_GM();\n";
    expect_codes += "    // 由modelinfo传入的待求解变量个数\n";
    expect_codes += "    int32_t num_var = 2;\n";
    expect_codes += "    // 由modelinfo传入的不等式约束个数\n";
    expect_codes += "    int32_t num_leq = 2;\n";
    expect_codes += "    // (可修改参数) 待求解变量的初始值,算法趋向于求初始值附近的局部最优解\n";
    expect_codes += "    uint64_t init_vars[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
    expect_codes += "    // (可修改参数) 待求解变量的上界,过大的上界将导致搜索范围与耗时增加,过小的上界更有可能获得较差的局部最优解\n";
    expect_codes += "    uint64_t upper_bound[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
    expect_codes += "    // (可修改参数) 待求解变量的下界,过小的下界将导致搜索范围与耗时增加,过大的下界更有可能获得较差的局部最优解\n";
    expect_codes += "    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};\n";
    expect_codes += "    // (可修改参数) 最后更新的待求解变量,设置为true的对应变量会更接近初始值\n";
    expect_codes += "    bool update_last[num_var] = {true, false};\n";
    expect_codes += "    // 初始化解的个数为0\n";
    expect_codes += "    int32_t solution_num = 0;\n";
    expect_codes += "    // 为求解器的输出分配内存\n";
    expect_codes += "    uint64_t* solution = new uint64_t[num_var * cfg.top_num];\n";
    expect_codes += "    // 通用求解器的输入参数\n";
    expect_codes += "    SolverInput input;\n";
    expect_codes += "    input.var_num = num_var;\n";
    expect_codes += "    input.leq_num = num_leq;\n";
    expect_codes += "    input.cur_vars = init_vars;\n";
    expect_codes += "    input.upper_bound = upper_bound;\n";
    expect_codes += "    input.lower_bound = lower_bound;\n";
    expect_codes += "    input.update_last = update_last;\n";
    expect_codes += "\n";
    
    expect_codes += "    GeneralSolverCase0* solver = new GeneralSolverCase0(cfg, tiling_data);\n";
    expect_codes += "    if (solver != nullptr) {\n";
    expect_codes += "        // 导入通用求解器的输入参数并完成初始化\n";
    expect_codes += "        if (solver -> Init(input)) {\n";
    expect_codes += "            // 运行通用求解器并获取算法的解\n";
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

    expect_codes += "    return false;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    EXPECT_EQ(codes, expect_codes);
}

TEST_F(ST_GENERAL_SOLVER_GEN, test_gen_solver_invoke)
{
    std::string codes = solver_ -> GenSolverInvokeFunc();
    std::string expect_codes = "";

    expect_codes += "bool GenCase0GeneralSolver(TilingData& tiling_data)\n";
    expect_codes += "{\n";

    expect_codes += "    /*\n";
    expect_codes += "    (可修改变量)\n";
    expect_codes += "    SolverConfig:用于控制通用求解器求解质量的超参数\n";
    expect_codes += "      top_num:保留目标函数最优的前top_num个解,用户可以打印这些解并从中选取较优项(默认值为5)\n";
    expect_codes += "      search_length:在可行域内执行局部搜索的搜索范围,当搜索范围内存在更优的解时会将该解视为候选\n";
    expect_codes += "        搜索范围越大,越有可能获取更优的解,但求解耗时更长(默认值为1)\n";
    expect_codes += "      iterations:启发式求解算法的迭代轮次上限,算法最多执行iterations次,并在满足早停逻辑时提前退出\n";
    expect_codes += "        在不满足早停逻辑的前提下,设置更大的iterations算法有机会取得更好的解,但求解耗时更长(默认值为500)\n";
    expect_codes += "      get_log:在每轮循环时输出tiling_data当前状态信息\n";
    expect_codes += "      simple_ver:用户可以选择使用的求解器版本(高效率版/高性能版)\n";
    expect_codes += "        高效率版采用二分搜索逻辑搜索更优解,变量求解顺序相对简单\n";
    expect_codes += "        高性能版会检查搜索范围内所有的可行解,同时采用更精细的变量求解顺序\n";
    expect_codes += "        高性能版的耗时相对更长,但是可能取到比高效率版更优的解(默认采用高效率版)\n";
    expect_codes += "      momentum_factor:更新变量信息时所采用的动量因子\n";
    expect_codes += "        在选取变量时,变量的动量值为momentum * momentum_factor + update_value * (1 - momentum_factor)\n";
    expect_codes += "        动量因子越大,求解器越可能反复选取同一个变量进行更新(默认值为0.9)\n";
    expect_codes += "    */\n";
    expect_codes += "    SolverConfig cfg;\n";
    expect_codes += "    cfg.top_num = 5;\n";
    expect_codes += "    cfg.search_length = 1;\n";
    expect_codes += "    cfg.iterations = 3;\n";
    expect_codes += "    cfg.get_log = false;\n";
    expect_codes += "    cfg.simple_ver = false;\n";
    expect_codes += "    cfg.momentum_factor = 0.9;\n";
    expect_codes += "\n";

    expect_codes += "    // 以下参数若未注明是可修改参数,则不建议修改\n";
    expect_codes += "    uint64_t x2 = tiling_data.get_x2();\n";
    expect_codes += "    uint64_t GM = tiling_data.get_GM();\n";
    expect_codes += "    // 由modelinfo传入的待求解变量个数\n";
    expect_codes += "    int32_t num_var = 2;\n";
    expect_codes += "    // 由modelinfo传入的不等式约束个数\n";
    expect_codes += "    int32_t num_leq = 2;\n";
    expect_codes += "    // (可修改参数) 待求解变量的初始值,算法趋向于求初始值附近的局部最优解\n";
    expect_codes += "    uint64_t init_vars[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
    expect_codes += "    // (可修改参数) 待求解变量的上界,过大的上界将导致搜索范围与耗时增加,过小的上界更有可能获得较差的局部最优解\n";
    expect_codes += "    uint64_t upper_bound[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
    expect_codes += "    // (可修改参数) 待求解变量的下界,过小的下界将导致搜索范围与耗时增加,过大的下界更有可能获得较差的局部最优解\n";
    expect_codes += "    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};\n";
    expect_codes += "    // (可修改参数) 最后更新的待求解变量,设置为true的对应变量会更接近初始值\n";
    expect_codes += "    bool update_last[num_var] = {true, false};\n";
    expect_codes += "    // 初始化解的个数为0\n";
    expect_codes += "    int32_t solution_num = 0;\n";
    expect_codes += "    // 为求解器的输出分配内存\n";
    expect_codes += "    uint64_t* solution = new uint64_t[num_var * cfg.top_num];\n";
    expect_codes += "    // 通用求解器的输入参数\n";
    expect_codes += "    SolverInput input;\n";
    expect_codes += "    input.var_num = num_var;\n";
    expect_codes += "    input.leq_num = num_leq;\n";
    expect_codes += "    input.cur_vars = init_vars;\n";
    expect_codes += "    input.upper_bound = upper_bound;\n";
    expect_codes += "    input.lower_bound = lower_bound;\n";
    expect_codes += "    input.update_last = update_last;\n";
    expect_codes += "\n";

    expect_codes += "    GeneralSolverCase0* solver = new GeneralSolverCase0(cfg, tiling_data);\n";
    expect_codes += "    if (solver != nullptr) {\n";
    expect_codes += "        // 导入通用求解器的输入参数并完成初始化\n";
    expect_codes += "        if (solver -> Init(input)) {\n";
    expect_codes += "            // 运行通用求解器并获取算法的解\n";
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

    expect_codes += "    return false;\n";
    expect_codes += "}\n";
    expect_codes += "\n";

    EXPECT_EQ(codes, expect_codes);
}