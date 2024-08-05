#include "tiling_data.h"
#include <memory>
namespace att {
class TilingCaseImpl {
 public:
  virtual Status DoTiling(TilingData &tilingData) = 0;
};
using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;
class case0L0TileSolver : public L0TileSolver {
  public:
    explicit case0L0TileSolver(L0TileInput &input) : L0TileSolver(input) {};
    void SetL1(uint32_t &value) { L1_ = value; }
    void SetL2(uint32_t &value) { L2_ = value; }
    void SetL0A(uint32_t &value) { L0A_ = value; }
    void SetL0B(uint32_t &value) { L0B_ = value; }
    void SetL0C(uint32_t &value) { L0C_ = value; }
    void SetCORENUM(uint32_t &value) { CORENUM_ = value; }
    bool CheckBufferUseValid() override;
  private:
    uint32_t L1_;
    uint32_t L2_;
    uint32_t L0A_;
    uint32_t L0B_;
    uint32_t L0C_;
    uint32_t CORENUM_;
};
bool case0L0TileSolver::CheckBufferUseValid() {
  uint32_t basem_size = input_.l0_vars[0];
  uint32_t basen_size = input_.l0_vars[1];
  uint32_t L0A =  (4 * basem_size * k_size);
  if (L0A > L0A_) {
    return false;
   };
  uint32_t L0B =  (4 * basen_size * k_size);
  if (L0B > L0B_) {
    return false;
   };
  uint32_t L0C =  (4 * basem_size * basen_size);
  if (L0C > L0C_) {
    return false;
   };
  return true;
}
class case0L2TileSolver : public L2TileSolver {
  public:
    explicit case0L2TileSolver(L2TileInput &input, TilingData &tilingData) : L2TileSolver(input), tilingData_(tilingData) {};
    uint32_t GetL2Use() override;
    bool IsClash() override;
};
uint32_t case0L2TileSolver::GetL2Use() {
  uint32_t tilem_size = input_.l2Vars[0].value;
  uint32_t tilen_size = input_.l2Vars[1].value;
  uint32_t l2Size = (((tilem_size + tilen_size) * 2 * k_size) + (2 * tilem_size * tilen_size));
  return l2Use;
}
bool case0L2TileSolver::IsClash(uint32_t &idx) {
  return false;
}
class GeneralSolvercase0 : public GeneralSolver
{
    public:
        GeneralSolvercase0(const SolverConfig& config, const TilingData& tilingData) : GeneralSolver(config) {
            k_size = tilingData.get_k_size();
            L1 = tilingData.get_L1();
            L2 = tilingData.get_L2();
            L0A = tilingData.get_L0A();
            L0B = tilingData.get_L0B();
            L0C = tilingData.get_L0C();
            CORENUM = tilingData.get_CORENUM();
        }

        void MapVarVal(uint32_t vars[]) override;
        double GetObj(uint32_t vars[]) override;
        double GetBuffCost(uint32_t vars[]) override;
        double GetLeqCost(uint32_t vars[]) override;
        bool CheckLocalValid(double leqs[], int32_t idx) override;
        void UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[]) override;
        void GetResult(int32_t solution_num, uint32_t* solution);
    private:
        const uint32_t basem_size_base_idx = 0;
        const uint32_t basen_size_base_idx = 1;
        const uint32_t stepm_size_div_align_idx = 2;
        const uint32_t stepn_size_div_align_idx = 3;
        const uint32_t tilem_size_div_align_idx = 4;
        const uint32_t tilen_size_div_align_idx = 5;
        uint32_t k_size;
        uint32_t L1;
        uint32_t L2;
        uint32_t L0A;
        uint32_t L0B;
        uint32_t L0C;
        uint32_t CORENUM;
};
double GeneralSolvercase0::GetObj(uint32_t vars[])
{
    double basem_size_base = static_cast<double>(vars[basem_size_base_idx]);
    double basen_size_base = static_cast<double>(vars[basen_size_base_idx]);
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    double tilem_size_div_align = static_cast<double>(vars[tilem_size_div_align_idx]);
    double tilen_size_div_align = static_cast<double>(vars[tilen_size_div_align_idx]);
    return max(((1/32 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (1/32 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align)), (1/16 * k_size * pow(2, (basem_size_base + basen_size_base))));
}
double GeneralSolvercase0::GetBuffCost(uint32_t vars[])
{
    double basem_size_base = static_cast<double>(vars[basem_size_base_idx]);
    double basen_size_base = static_cast<double>(vars[basen_size_base_idx]);
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    double tilem_size_div_align = static_cast<double>(vars[tilem_size_div_align_idx]);
    double tilen_size_div_align = static_cast<double>(vars[tilen_size_div_align_idx]);
    return ((min(0, ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2)) * min(0, ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2))) + (min(0, ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C)) * min(0, ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C))) + (min(0, ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM)) * min(0, ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM))) + (min(0, ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1)) * min(0, ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1))) + (min(0, ((64 * k_size * pow(2, basem_size_base)) - L0A)) * min(0, ((64 * k_size * pow(2, basem_size_base)) - L0A))) + (min(0, ((64 * k_size * pow(2, basen_size_base)) - L0B)) * min(0, ((64 * k_size * pow(2, basen_size_base)) - L0B))));
}
double GeneralSolvercase0::GetLeqCost(uint32_t vars[])
{
    double basem_size_base = static_cast<double>(vars[basem_size_base_idx]);
    double basen_size_base = static_cast<double>(vars[basen_size_base_idx]);
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    double tilem_size_div_align = static_cast<double>(vars[tilem_size_div_align_idx]);
    double tilen_size_div_align = static_cast<double>(vars[tilen_size_div_align_idx]);
    return ((max(0, ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2)) * max(0, ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2))) + (max(0, ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C)) * max(0, ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C))) + (max(0, ((16 * tilem_size_div_align) - (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align))) * max(0, ((16 * tilem_size_div_align) - (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align)))) + (max(0, ((16 * tilen_size_div_align) - (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align))) * max(0, ((16 * tilen_size_div_align) - (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align)))) + (max(0, ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM)) * max(0, ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM))) + (max(0, ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1)) * max(0, ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1))) + (max(0, ((64 * k_size * pow(2, basem_size_base)) - L0A)) * max(0, ((64 * k_size * pow(2, basem_size_base)) - L0A))) + (max(0, ((64 * k_size * pow(2, basen_size_base)) - L0B)) * max(0, ((64 * k_size * pow(2, basen_size_base)) - L0B))));
}
bool GeneralSolvercase0::CheckLocalValid(double leqs[], int32_t idx)
{
    if (idx == 0) {
        return leqs[0] <= 0 && leqs[2] <= 0 && leqs[4] <= 0 && leqs[5] <= 0 && leqs[6] <= 0;
    } else if (idx == 1) {
        return leqs[0] <= 0 && leqs[3] <= 0 && leqs[4] <= 0 && leqs[5] <= 0 && leqs[7] <= 0;
    } else if (idx == 2) {
        return leqs[0] <= 0 && leqs[5] <= 0 && leqs[6] <= 0;
    } else if (idx == 3) {
        return leqs[0] <= 0 && leqs[5] <= 0 && leqs[7] <= 0;
    } else if (idx == 4) {
        return leqs[1] <= 0 && leqs[5] <= 0 && leqs[6] <= 0;
    } else if (idx == 5) {
        return leqs[1] <= 0 && leqs[5] <= 0 && leqs[7] <= 0;
    }
}

void GeneralSolvercase0::UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[])
{
    double basem_size_base = static_cast<double>(vars[basem_size_base_idx]);
    double basen_size_base = static_cast<double>(vars[basen_size_base_idx]);
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    double tilem_size_div_align = static_cast<double>(vars[tilem_size_div_align_idx]);
    double tilen_size_div_align = static_cast<double>(vars[tilen_size_div_align_idx]);
    if (idx == 0) {
        leqs[0] = ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1);
        leqs[2] = ((64 * k_size * pow(2, basem_size_base)) - L0A);
        leqs[4] = ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[6] = ((16 * tilem_size_div_align) - (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align));
    } else if (idx == 1) {
        leqs[0] = ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1);
        leqs[3] = ((64 * k_size * pow(2, basen_size_base)) - L0B);
        leqs[4] = ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[7] = ((16 * tilen_size_div_align) - (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align));
    } else if (idx == 2) {
        leqs[0] = ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[6] = ((16 * tilem_size_div_align) - (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align));
    } else if (idx == 3) {
        leqs[0] = ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[7] = ((16 * tilen_size_div_align) - (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align));
    } else if (idx == 4) {
        leqs[1] = ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[6] = ((16 * tilem_size_div_align) - (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align));
    } else if (idx == 5) {
        leqs[1] = ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[7] = ((16 * tilen_size_div_align) - (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align));
    } else if (idx == -1) {
        leqs[0] = ((4 * k_size * max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) + (4 * k_size * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) - L1);
        leqs[1] = ((((16 * tilem_size_div_align) + (16 * tilen_size_div_align)) * 2 * k_size) + (512 * tilem_size_div_align * tilen_size_div_align) - L2);
        leqs[2] = ((64 * k_size * pow(2, basem_size_base)) - L0A);
        leqs[3] = ((64 * k_size * pow(2, basen_size_base)) - L0B);
        leqs[4] = ((1024 * pow(2, (basem_size_base + basen_size_base))) - L0C);
        leqs[5] = ((256 * tilem_size_div_align * tilen_size_div_align / (max(128, (16 * pow(2, basen_size_base))) * max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[6] = ((16 * tilem_size_div_align) - (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align));
        leqs[7] = ((16 * tilen_size_div_align) - (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align));
    }
}

void GeneralSolvercase0::MapVarVal(uint32_t vars[])
{
    double basem_size_base = static_cast<double>(vars[basem_size_base_idx]);
    double basen_size_base = static_cast<double>(vars[basen_size_base_idx]);
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    double tilem_size_div_align = static_cast<double>(vars[tilem_size_div_align_idx]);
    double tilen_size_div_align = static_cast<double>(vars[tilen_size_div_align_idx]);
    std::cout << "tilem_size = " << (16 * tilem_size_div_align) << std::endl;
    std::cout << "stepm_size = " << (max(16, (16 * pow(2, basem_size_base))) * stepm_size_div_align) << std::endl;
    std::cout << "basem_size = " << (16 * pow(2, basem_size_base)) << std::endl;
    std::cout << "tilen_size = " << (16 * tilen_size_div_align) << std::endl;
    std::cout << "stepn_size = " << (max(128, (16 * pow(2, basen_size_base))) * stepn_size_div_align) << std::endl;
    std::cout << "basen_size = " << (16 * pow(2, basen_size_base)) << std::endl;
}

void GeneralSolvercase0::GetResult(int32_t solution_num, uint32_t* solution)
{
    std::cout << "solution num = " << solution_num << std::endl;
    for (int32_t i = 0; i < solution_num; i++) {
        std::cout << "Top" << (i + 1) << ":" << std::endl;
        MapVarVal(solution + i * GetVarNum());
        std::cout << std::endl;
    }
}


class TilingCase0Impl : public TilingCaseImpl {
 public:
  Status DoTiling(TilingData &tilingData) override {
  L0TileInput input;
  input.l0_vars = new(std::nothrow) L0Var[2];
  input.size = 2;
  L0Var basem_size;
  basem_size.maxValue = tilingData.get_m();
  basem_size.bind_multicore = 1;
  basem_size.align = 16;
  basem_size.prompt_align = 16;
  input.l0_vars[0] = basem_size;
  L0Var basen_size;
  basen_size.maxValue = tilingData.get_n();
  basen_size.bind_multicore = 1;
  basen_size.align = 16;
  basen_size.prompt_align = 128;
  input.l0_vars[1] = basen_size;
  case0L0TileSolver solver(input);
  solver.SetL1(tilingData.harwareInfo.L1);
  solver.SetL2(tilingData.harwareInfo.L2);
  solver.SetL0A(tilingData.harwareInfo.L0A);
  solver.SetL0B(tilingData.harwareInfo.L0B);
  solver.SetL0C(tilingData.harwareInfo.L0C);
  solver.SetCORENUM(tilingData.harwareInfo.CORENUM);
  solver.Run();
  uint32_t *output = solver.GetOutput();
  tilingData.set_basem_size(output[0]);
  tilingData.set_basen_size(output[1]);
  L2TileInput input;
  input.l2Vars = new(std::nothrow) L2Var[2];
  input.size = 2;
  input.coreNum = tilingData.hardwareInfo.get_coreNum();
  input.l2Size = 128 * 1024 * 1024;
  L2Var tilem_size;
  tilem_size.maxValue = tilingData.get_m();
  tilem_size.align = 16;
  tilem_size.baseVal = tilingData.get_basem_size();
  input.l2Vars[0] = tilem_size;
  L2Var tilen_size;
  tilen_size.maxValue = tilingData.get_n();
  tilen_size.align = 16;
  tilen_size.baseVal = tilingData.get_basen_size();
  input.l2Vars[1] = tilen_size;
  case0L2TileSolver l2Solver(input, tilingData);
  l2Solver.Run();
  uint32_t *output = l2Solver.GetL2Tile();
  tilingData.set_tilem_size(output[0]);
  tilingData.set_tilen_size(output[1]);
bool GenGeneralSolver(TilingData& tilingData)
{
    int32_t top_num = 5;
    int32_t search_length = 1;
    int32_t iterations = 3;
    bool get_log = false;
    bool simple_ver = false;
    double momentum_factor = 0.9;
    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};

    uint32_t k_size = tilingData.get_k_size();
    uint32_t L1 = tilingData.get_L1();
    uint32_t L2 = tilingData.get_L2();
    uint32_t L0A = tilingData.get_L0A();
    uint32_t L0B = tilingData.get_L0B();
    uint32_t L0C = tilingData.get_L0C();
    uint32_t CORENUM = tilingData.get_CORENUM();
    int32_t num_var = 6;
    int32_t num_leq = 8;
    uint32_t init_vars[num_var] = {(log((1/16 * m_size)) / (log(2))), (log((1/16 * n_size)) / (log(2))), (m_size / (max(16, (16 * pow(2, basem_size_base))))), (n_size / (max(128, (16 * pow(2, basen_size_base))))), (1/16 * m_size), (1/16 * n_size)};
    uint32_t upper_bound[num_var] = {(log((1/16 * m_size)) / (log(2))), (log((1/16 * n_size)) / (log(2))), (m_size / (max(16, (16 * pow(2, basem_size_base))))), (n_size / (max(128, (16 * pow(2, basen_size_base))))), (1/16 * m_size), (1/16 * n_size)};
    bool update_last[num_var] = {true, true, true, true, true, true};
    int32_t solution_num = 0;
    uint32_t* solution = new uint32_t[num_var * top_num];
    SolverInput input = {num_var, num_leq, upper_bound, init_vars, update_last};

    GeneralSolvercase0* solver = new GeneralSolvercase0(cfg, tilingData);
    if (solver -> Init(input)) {
        if (solver -> Run(solution_num, solution)) {
            solver -> GetResult(solution_num, solution);
            return true;
        }
    }
    delete solver;
    delete[] solution;
    return false;
}


    return SUCCESS;
  }
};
Status GetTiling(TilingData &tilingData, uint32_t tilingCaseId) {
  TilingCaseImplPtr tilingCaseImplPtr;
  switch(tilingCaseId) {
    case 0u:
      tilingCaseImplPtr = std::make_shared<TilingCase0Impl>();
      break;
    default:
      return FAILED;
  }
  if (tilingCaseImplPtr == nullptr) {
    return FAILED;
  }
  const auto ret = tilingCaseImplPtr->DoTiling(tilingData);
  if (ret != SUCCESS) {
    return ret;
  }
  return SUCCESS;
}
} // namespace att
