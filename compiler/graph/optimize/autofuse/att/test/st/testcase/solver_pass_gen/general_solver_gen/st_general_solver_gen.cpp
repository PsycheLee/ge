#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "generator/solver_pass_gen/general_solver/general_solver_gen.h"

using namespace att;

class ST_GENERAL_SOLVER_GEN : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
    Expr x0 = Var("x0", true, true);
    Expr x1 = Var("x1", true, true);
    Expr x2 = Var("x2", true, true);
    Expr x3 = Var("x3", true, true);
    Expr a = Var("a", true, true);

    solver_ = new GeneralSolverGen("Case0", "TilingData");
    solver_->SetSearchArgs({x0, x1, x3});

    std::map<Expr, Expr> expr_relation;
    std::map<Expr, Expr> vars_relation;
    vars_relation[x0] = x0;
    vars_relation[x1] = x1;
    solver_->SetExprRelation(expr_relation, vars_relation);

    std::map<Expr, uint32_t> const_args;
    const_args[a] = 0;
    solver_->SetConstArgs(const_args);
    solver_->SetSolvedArgs({x2});

    std::map<PipeType, Expr> obj;
    obj[PipeType::AIC_MTE1] = Add(x0, x1);
    solver_->SetObj(obj);

    std::map<HardwareDef, Expr> buffer_cons;
    buffer_cons[HardwareDef::GM] = Add(x0, x1);

    solver_->SetBufferCons(buffer_cons);
    solver_->SetCutCons({Sub(Add(x0, x1), a)});

    std::map<Expr, Expr> max_value;
    std::map<Expr, Expr> min_value;
    max_value[x0] = Mul(IntImm(2), a);
    max_value[x1] = Mul(IntImm(2), a);
    min_value[x0] = IntImm(1);
    min_value[x1] = IntImm(1);
    solver_->SetMaxValue(max_value);
    solver_->SetMinValue(min_value);

    solver_->SetInnestDim({x0});
    solver_->FixVar(2, 1);
    solver_->FixRange(0, 1, 5);
  }

  void TearDown() override {}
  GeneralSolverGen *solver_;
};

TEST_F(ST_GENERAL_SOLVER_GEN, test_gen_solver_impl) {
#include <iostream>
  std::string codes = solver_->GenSolverImpl();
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
  expect_codes += "  bool RecordBestVarVal(double obj)\n";
  expect_codes += "    待求解变量的当前值所对应的目标函数寻优\n";
  expect_codes += "Run函数可以使用下述参数辅助求解:\n";
  expect_codes += "  cons_info_->leqs, double类型的数组, 用于记录不等式约束的函数值, 其下标含义如下:\n";
  expect_codes += "    cons_info_->leqs[0] = (x0 + x1 - hbm_size)\n";
  expect_codes += "    cons_info_->leqs[1] = (x0 + x1 - a)\n";
  expect_codes += "  var_info_->cur_vars, uint64_t类型的数组, 用于记录待求解变量的当前值, 其下标含义如下:\n";
  expect_codes += "    var_info_->cur_vars[0] = x3\n";
  expect_codes += "  var_info_->upper_bound, uint64_t类型的数组, 用于记录待求解变量的上界\n";
  expect_codes += "  var_info_->lower_bound, uint64_t类型的数组, 用于记录待求解变量的下界\n";
  expect_codes += "*/\n";
  expect_codes += "class GeneralSolverCase0 : public GeneralSolver\n";
  expect_codes += "{\n";
  expect_codes += "    public:\n";
  expect_codes +=
      "        explicit GeneralSolverCase0(SolverConfig& config, TilingData& tiling_data) : "
      "GeneralSolver(config) {\n";
  expect_codes += "            hbm_size = tiling_data.get_hbm_size();\n";
  expect_codes += "            x2 = tiling_data.get_x2();\n";
  expect_codes += "        }\n\n";
  expect_codes += "        double GetObj(uint64_t* vars) override;\n";
  expect_codes += "        double GetBuffCost(uint64_t* vars) override;\n";
  expect_codes += "        double GetLeqCost(uint64_t* vars) override;\n";
  expect_codes += "        bool CheckLocalValid(double* leqs, int32_t idx) override;\n";
  expect_codes += "        void DisplayVarVal(uint64_t* vars) override;\n";
  expect_codes += "        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;\n";
  expect_codes += "        double Gethbm_sizeCost(uint64_t* vars);\n";
  expect_codes += "        void MapVarVal(uint64_t* vars, TilingData& tiling_data);\n";
  expect_codes +=
      "        void GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data);\n";
  expect_codes += "    private:\n";
  expect_codes += "        const uint64_t x0_idx = 0;\n";
  expect_codes += "        const uint64_t x1_idx = 1;\n";
  expect_codes += "        uint64_t x3{1};\n";
  expect_codes += "        uint64_t a{0};\n";
  expect_codes += "        uint64_t hbm_size;\n";
  expect_codes += "        uint64_t x2;\n";
  expect_codes += "};\n";

  expect_codes += "/*\n";
  expect_codes += "函数名:Gethbm_sizeCost(重要函数)\n";
  expect_codes += "功能描述:\n";
  expect_codes += "  根据待求解变量值hbm_size缓存占用信息(occupy-buff)\n";
  expect_codes += "输入参数:\n";
  expect_codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
  expect_codes += "*/\n";
  expect_codes += "double GeneralSolverCase0::Gethbm_sizeCost(uint64_t* vars)\n";
  expect_codes += "{\n";
  expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
  expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
  expect_codes += "    return (x0 + x1 - hbm_size);\n";
  expect_codes += "}\n";
  expect_codes += "\n";

  expect_codes += "/*\n";
  expect_codes += "函数名:GetObj(重要函数)\n";
  expect_codes += "功能描述:\n";
  expect_codes += "  根据待求解变量值输出目标函数的罚函数(sigma(max(0, leq)^2))\n";
  expect_codes += "输入参数:\n";
  expect_codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
  expect_codes += "*/\n";
  expect_codes += "double GeneralSolverCase0::GetObj(uint64_t* vars)\n";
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
  expect_codes += "double GeneralSolverCase0::GetBuffCost(uint64_t* vars)\n";
  expect_codes += "{\n";
  expect_codes += "    double hbm_size_cost = Gethbm_sizeCost(vars);\n";
  expect_codes += "    return (Min(0, hbm_size_cost) * Min(0, hbm_size_cost));\n";
  expect_codes += "}\n";

  expect_codes += "/*\n";
  expect_codes += "函数名:GetLeqCost(重要函数)\n";
  expect_codes += "功能描述:\n";
  expect_codes += "  根据待求解变量值输出不等式约束的罚函数(sigma(max(0, leq)^2))\n";
  expect_codes += "输入参数:\n";
  expect_codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
  expect_codes += "*/\n";
  expect_codes += "double GeneralSolverCase0::GetLeqCost(uint64_t* vars)\n";
  expect_codes += "{\n";
  expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
  expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
  expect_codes += "    double hbm_size_cost = Gethbm_sizeCost(vars);\n";
  expect_codes += "    double leq1_cost = (x0 + x1 - a);\n";
  expect_codes += "    return ((Max(0, hbm_size_cost) * Max(0, hbm_size_cost)) + (Max(0, leq1_cost) * Max(0, leq1_cost)));\n";
  expect_codes += "}\n";

  expect_codes += "bool GeneralSolverCase0::CheckLocalValid(double* leqs, int32_t idx)\n";
  expect_codes += "{\n";
  expect_codes += "    if (idx == x0_idx) {\n";
  expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
  expect_codes += "    } else if (idx == x1_idx) {\n";
  expect_codes += "        return leqs[0] <= 0 && leqs[1] <= 0;\n";
  expect_codes += "    }\n";
  expect_codes += "    return true;\n";
  expect_codes += "}\n";
  expect_codes += "\n";

  expect_codes += "void GeneralSolverCase0::UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs)\n";
  expect_codes += "{\n";
  expect_codes += "    double x0 = static_cast<double>(vars[x0_idx]);\n";
  expect_codes += "    double x1 = static_cast<double>(vars[x1_idx]);\n";
  expect_codes += "    if (idx == x0_idx) {\n";
  expect_codes += "        leqs[0] = (x0 + x1 - hbm_size);\n";
  expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
  expect_codes += "    } else if (idx == x1_idx) {\n";
  expect_codes += "        leqs[0] = (x0 + x1 - hbm_size);\n";
  expect_codes += "        leqs[1] = (x0 + x1 - a);\n";
  expect_codes += "    } else if (idx == -1) {\n";
  expect_codes += "        leqs[0] = (x0 + x1 - hbm_size);\n";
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

  expect_codes +=
      "void GeneralSolverCase0::GetResult(int32_t solution_num, uint64_t* solution, TilingData& "
      "tiling_data)\n{\n";
  expect_codes += "    if (solution_num > 0) {\n";
  expect_codes += "        ATT_LOG(\"Filling tilingdata for Case0, objective value = \" + std::to_string(GetObj(solution)))\n";
  expect_codes += "        MapVarVal(solution, tiling_data);\n";
  expect_codes += "    }\n";
  expect_codes += "}\n\n";

  expect_codes += "bool GenCase0GeneralSolver(TilingData& tiling_data)\n";
  expect_codes += "{\n";

  expect_codes += "    SolverConfig cfg;\n";
  expect_codes += "    cfg.top_num = cfg_top_num;\n";
  expect_codes += "    cfg.search_length = cfg_search_length;\n";
  expect_codes += "    cfg.iterations = cfg_iterations;\n";
  expect_codes += "    cfg.get_log = cfg_get_log;\n";
  expect_codes += "    cfg.simple_ver = cfg_simple_ver;\n";
  expect_codes +=
      "    cfg.momentum_factor = cfg_momentum_factor > 1 ? 1 : (cfg_momentum_factor < 0 ? 0 : cfg_momentum_factor);\n";
  expect_codes += "\n";

  expect_codes += "    // 以下参数若未注明是可修改参数,则不建议修改\n";
  expect_codes += "    // 由modelinfo传入的待求解变量个数\n";
  expect_codes += "    int32_t num_var = 2;\n";
  expect_codes += "    // 由modelinfo传入的不等式约束个数\n";
  expect_codes += "    int32_t num_leq = 2;\n";
  expect_codes += "    // (可修改参数) 待求解变量的初始值,算法趋向于求初始值附近的局部最优解\n";
  expect_codes += "    uint64_t init_vars[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
  expect_codes +=
      "    // (可修改参数) "
      "待求解变量的上界,过大的上界将导致搜索范围与耗时增加,过小的上界更有可能获得较差的局部最优解\n";
  expect_codes += "    uint64_t upper_bound[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
  expect_codes +=
      "    // (可修改参数) "
      "待求解变量的下界,过小的下界将导致搜索范围与耗时增加,过大的下界更有可能获得较差的局部最优解\n";
  expect_codes += "    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};\n";
  expect_codes += "    // (可修改参数) 最后更新的待求解变量,设置为true的对应变量会更接近初始值\n";
  expect_codes += "    bool update_last[num_var] = {true, false};\n";
  expect_codes += "    // 初始化解的个数为0\n";
  expect_codes += "    int32_t solution_num = 0;\n";
  expect_codes += "    // 为求解器的输出分配内存\n";
  expect_codes += "    uint64_t* solution = new(std::nothrow) uint64_t[num_var * cfg.top_num];\n";
  expect_codes += "    if (solution == nullptr)\n";
  expect_codes += "    {\n";
  expect_codes += "        ATT_LOG(\"Create solution failed!\");\n";
  expect_codes += "        return false;\n";
  expect_codes += "    }\n";
  expect_codes += "    // 通用求解器的输入参数\n";
  expect_codes += "    SolverInput input;\n";
  expect_codes += "    input.var_num = num_var;\n";
  expect_codes += "    input.leq_num = num_leq;\n";
  expect_codes += "    input.cur_vars = init_vars;\n";
  expect_codes += "    input.upper_bound = upper_bound;\n";
  expect_codes += "    input.lower_bound = lower_bound;\n";
  expect_codes += "    input.update_last = update_last;\n";
  expect_codes += "\n";

  expect_codes += "    GeneralSolverCase0* solver = new(std::nothrow) GeneralSolverCase0(cfg, tiling_data);\n";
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
  expect_codes += "    if (solver != nullptr) {\n";
  expect_codes += "        delete solver;\n";
  expect_codes += "    }\n";
  expect_codes += "    if (solution != nullptr) {\n";
  expect_codes += "        delete[] solution;\n";
  expect_codes += "    }\n";

  expect_codes += "    return false;\n";
  expect_codes += "}\n";
  expect_codes += "\n";

  EXPECT_EQ(codes, expect_codes);
}

TEST_F(ST_GENERAL_SOLVER_GEN, test_gen_solver_invoke) {
  std::string codes = solver_->GenSolverInvokeFunc();
  std::string expect_codes = "";

  expect_codes += "bool GenCase0GeneralSolver(TilingData& tiling_data)\n";
  expect_codes += "{\n";

  expect_codes += "    SolverConfig cfg;\n";
  expect_codes += "    cfg.top_num = cfg_top_num;\n";
  expect_codes += "    cfg.search_length = cfg_search_length;\n";
  expect_codes += "    cfg.iterations = cfg_iterations;\n";
  expect_codes += "    cfg.get_log = cfg_get_log;\n";
  expect_codes += "    cfg.simple_ver = cfg_simple_ver;\n";
  expect_codes +=
      "    cfg.momentum_factor = cfg_momentum_factor > 1 ? 1 : (cfg_momentum_factor < 0 ? 0 : cfg_momentum_factor);\n";
  expect_codes += "\n";

  expect_codes += "    // 以下参数若未注明是可修改参数,则不建议修改\n";
  expect_codes += "    // 由modelinfo传入的待求解变量个数\n";
  expect_codes += "    int32_t num_var = 2;\n";
  expect_codes += "    // 由modelinfo传入的不等式约束个数\n";
  expect_codes += "    int32_t num_leq = 2;\n";
  expect_codes += "    // (可修改参数) 待求解变量的初始值,算法趋向于求初始值附近的局部最优解\n";
  expect_codes += "    uint64_t init_vars[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
  expect_codes +=
      "    // (可修改参数) "
      "待求解变量的上界,过大的上界将导致搜索范围与耗时增加,过小的上界更有可能获得较差的局部最优解\n";
  expect_codes += "    uint64_t upper_bound[num_var] = {static_cast<uint64_t>(5), static_cast<uint64_t>((2 * a))};\n";
  expect_codes +=
      "    // (可修改参数) "
      "待求解变量的下界,过小的下界将导致搜索范围与耗时增加,过大的下界更有可能获得较差的局部最优解\n";
  expect_codes += "    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};\n";
  expect_codes += "    // (可修改参数) 最后更新的待求解变量,设置为true的对应变量会更接近初始值\n";
  expect_codes += "    bool update_last[num_var] = {true, false};\n";
  expect_codes += "    // 初始化解的个数为0\n";
  expect_codes += "    int32_t solution_num = 0;\n";
  expect_codes += "    // 为求解器的输出分配内存\n";
  expect_codes += "    uint64_t* solution = new(std::nothrow) uint64_t[num_var * cfg.top_num];\n";
  expect_codes += "    if (solution == nullptr)\n";
  expect_codes += "    {\n";
  expect_codes += "        ATT_LOG(\"Create solution failed!\");\n";
  expect_codes += "        return false;\n";
  expect_codes += "    }\n";
  expect_codes += "    // 通用求解器的输入参数\n";
  expect_codes += "    SolverInput input;\n";
  expect_codes += "    input.var_num = num_var;\n";
  expect_codes += "    input.leq_num = num_leq;\n";
  expect_codes += "    input.cur_vars = init_vars;\n";
  expect_codes += "    input.upper_bound = upper_bound;\n";
  expect_codes += "    input.lower_bound = lower_bound;\n";
  expect_codes += "    input.update_last = update_last;\n";
  expect_codes += "\n";

  expect_codes += "    GeneralSolverCase0* solver = new(std::nothrow) GeneralSolverCase0(cfg, tiling_data);\n";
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
  expect_codes += "    if (solver != nullptr) {\n";
  expect_codes += "        delete solver;\n";
  expect_codes += "    }\n";
  expect_codes += "    if (solution != nullptr) {\n";
  expect_codes += "        delete[] solution;\n";
  expect_codes += "    }\n";

  expect_codes += "    return false;\n";
  expect_codes += "}\n";
  expect_codes += "\n";

  EXPECT_EQ(codes, expect_codes);
}