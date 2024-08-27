#include "tiling_data.h"
#include <memory>
#include <cmath>
#include <cstdlib>
#include <memory.h>
#include <iostream>
#include <algorithm>
#ifdef OPEN_TILING_CTX
#include "exe_graph/runtime/tiling_context.h"
#endif
#ifdef DEBUG
#define ATT_LOG(log)
  do {
    std::cout << "[ERROR]" << log << std::endl;
  } while (0)
#else
#define ATT_LOG(log)
#endif
namespace optiling {
static const uint32_t candidate_size = 7u;
static const uint32_t candidate_value[] = {16u, 32u, 64u, 128u, 256u, 512u, 1024u};
static const double CORE_NUM_RATIO = 0.6f;
static const uint32_t UPPER_BOUND_RATIO = 2u;
static const uint32_t MAX_L0_VAR_NUM = 3u;
struct L0Var {
  uint32_t max_value{0u};
  bool bind_multicore{false};
  uint32_t align{0u};
  uint32_t prompt_align{0u};
  uint32_t idx;
  uint32_t value{0u};
};

struct L0TileInput {
  L0Var *l0_vars{nullptr};
  uint32_t size;
  uint32_t core_num;
};

static bool L0VarCmp(L0Var a, L0Var b) {
  if (a.bind_multicore && !b.bind_multicore) {
    return true;
  }
  if (!a.bind_multicore && b.bind_multicore) {
    return false;
  }
  return a.prompt_align > b.prompt_align;
}

class L0TileSolver {
public:
  explicit L0TileSolver(L0TileInput input) : input_(input) {}
  L0TileSolver() {}
  ~L0TileSolver() {
    if (sortedvars_ != nullptr) {
      delete[] sortedvars_;
    }
    if (output_ != nullptr) {
      delete[] output_;
    }
  }
  bool Run();
  uint32_t *GetOutput() { return output_; }

protected:
  virtual bool CheckBufferUseValid() = 0;
  L0TileInput input_;
  uint32_t *output_{nullptr};

private:
  bool CheckInput();
  void InitInput();
  bool CheckOutput();
  void UpdateAlign();
  uint32_t GetBestAlign(uint32_t i) const;
  void IterativeRun(uint32_t loop_id, uint32_t *best_var_value);
  int32_t MaxCoreNum(const L0Var *l0_vars, const uint32_t &core_num);
  uint32_t GetMacUse() const;
  L0Var *sortedvars_{nullptr};
  int32_t max_corenum_{-1};
  int32_t max_macuse_{-1};
};

uint32_t L0TileSolver::GetBestAlign(uint32_t i) const{
  uint32_t ori_value = input_.l0_vars[i].max_value;
  uint32_t min_align = input_.l0_vars[i].align;
  uint32_t max_align = input_.l0_vars[i].prompt_align;
  uint32_t ori_align = min_align;
  uint32_t max_value = std::min(ori_value, max_align);
  while (ori_align <= max_value) {
    ori_align = ori_align << 1;
  }
  if (ori_align == min_align) {
    return min_align;
  }
  return std::max(1u, ori_align >> 1);
}

int32_t L0TileSolver::MaxCoreNum(const L0Var *l0_vars, const uint32_t &core_num) {
  uint32_t total_block_size = 1u;
  for (uint32_t i = 0u; i < input_.size; i++) {
    auto var = l0_vars[i];
    uint32_t block_num =
        var.bind_multicore
            ? ((var.max_value + std::max(var.value, var.prompt_align) - 1)) /
                  std::max(var.value, var.prompt_align)
            : 1;
    total_block_size *= block_num;
  }
  int32_t max_core_num =
      total_block_size > core_num ? core_num : total_block_size;
  return max_core_num;
}

uint32_t L0TileSolver::GetMacUse() const {
  uint32_t usage = 1u;
  for (uint32_t j = 0; j < input_.size; j++) {
    usage *= input_.l0_vars[j].value;
  }
  return usage;
}

void L0TileSolver::IterativeRun(uint32_t loop_id, uint32_t *best_var_value) {
  for (uint32_t i = 0u; i < candidate_size; i++) {
    uint32_t candi_value = candidate_value[i];
    const auto &l0_tile = sortedvars_[loop_id];
    uint32_t upper_bound = l0_tile.max_value * UPPER_BOUND_RATIO;
    if (candi_value >= upper_bound) {
      continue;
    }
    if ((candi_value % l0_tile.prompt_align != 0) &&
        (l0_tile.prompt_align % candi_value != 0)) {
      continue;
    }
    auto idx = l0_tile.idx;
    input_.l0_vars[idx].value = candi_value;
    if (loop_id == input_.size - 1) {
      if (!CheckBufferUseValid()) {
        break;
      }
      int32_t usage = GetMacUse();
      int32_t core_num = MaxCoreNum(input_.l0_vars, input_.core_num);
      if (((core_num >= max_corenum_) ||
           (core_num >= static_cast<int32_t>(input_.core_num * CORE_NUM_RATIO))) &&
          (usage >= max_macuse_)) {
        max_corenum_ = core_num;
        max_macuse_ = usage;
        for (uint32_t k = 0u; k < input_.size; k++) {
          best_var_value[k] = input_.l0_vars[k].value;
        }
      }
    } else {
      IterativeRun(loop_id + 1, best_var_value);
    }
  }
}

void L0TileSolver::UpdateAlign() {
  for (uint32_t i = 0u; i < input_.size; i++) {
    uint32_t best_align = GetBestAlign(i);
    input_.l0_vars[i].prompt_align = best_align;
  }
}

bool L0TileSolver::CheckInput() {
  if (input_.l0_vars == nullptr) {
    ATT_LOG("Input basevar is null");
    return false;
  }
  if (input_.size == 0u) {
    ATT_LOG("Size is 0, no l0 arg to be solved");
    return false;
  }
  if (input_.size > MAX_L0_VAR_NUM) {
    ATT_LOG("L0 solver does not support more than 3 input args");
    return false;
  }
  if (input_.core_num == 0) {
    ATT_LOG("Corenum is 0");
    return false;
  }
  for (uint32_t i = 0u; i < input_.size; i++) {
    auto var = input_.l0_vars[i];
    if ((var.max_value == 0) || (var.align == 0) || (var.prompt_align == 0)) {
      ATT_LOG("Input [" + std::to_string(i) + "] exists 0");
      return false;
    }
    if (var.align > var.prompt_align) {
      ATT_LOG("Input [" + std::to_string(i) +
             "] align is larger than prompt align");
      return false;
    }
  }
  return true;
}

void L0TileSolver::InitInput() {
  for (uint32_t i = 0u; i < input_.size; i++) {
    auto &var = input_.l0_vars[i];
    var.max_value = (var.max_value + var.align - 1) / var.align * var.align;
    var.idx = i;
  }
}

bool L0TileSolver::CheckOutput() {
  if (output_ == nullptr) {
    ATT_LOG("Output is null");
    return false;
  }
  for (uint32_t i = 0u; i < input_.size; i++) {
    if (output_[i] == 0u) {
      ATT_LOG("Output [" + std::to_string(i) + "] is 0");
      return false;
    }
  }
  return true;
}

bool L0TileSolver::Run() {
  if (!CheckInput()) {
    ATT_LOG("Check input failed");
    return false;
  }
  InitInput();
  UpdateAlign();
  sortedvars_ = new(std::nothrow) L0Var[input_.size];
  output_ = new(std::nothrow) uint32_t[input_.size]();
  std::copy(input_.l0_vars, input_.l0_vars + input_.size, sortedvars_);
  std::sort(sortedvars_, sortedvars_ + input_.size, L0VarCmp);
  IterativeRun(0u, output_);
  if (!CheckOutput()) {
    ATT_LOG("Check output failed");
    return false;
  }
  return true;
}
}  // namespace att
namespace optiling {
const uint32_t EMPIRIC_L2_SIZE = 128 * 1024 * 1024u;
uint32_t CeilDivision(uint32_t a, uint32_t b) {
  if (b == 0) {
    return 0;
  }
  return uint32_t((a + b - 1) / b);
}

struct L2Var {
  uint32_t max_value{0};
  uint32_t align{0};
  uint32_t base_val{0};
  uint32_t value{0};
};

struct L2TileInput {
  L2Var *l2_vars{nullptr};
  uint32_t size{0};
  uint32_t core_num{0};
  uint32_t l2_size{0};
};

class L2TileSolver {
public:
  explicit L2TileSolver(L2TileInput input) : input_(input) {};
  L2TileSolver() {}
  ~L2TileSolver() {
    if (blocknum_per_tile_ != nullptr) {
      delete[] blocknum_per_tile_;
    }
    if (size_per_tile_ != nullptr) {
      delete[] size_per_tile_;
    }
    if (tilenum_ != nullptr) {
      delete[] tilenum_;
    }
    if (total_blocknum_ != nullptr) {
      delete[] total_blocknum_;
    }
  }
  bool Run();
  uint32_t *GetL2Tile() { return size_per_tile_; }

protected:
  virtual uint32_t GetL2Use() = 0;
  virtual bool IsClash(uint32_t idx) = 0;
  L2TileInput input_;
  uint32_t used_corenum_{1};
  uint32_t *blocknum_per_tile_{nullptr};
  uint32_t *size_per_tile_{nullptr};
  uint32_t *tilenum_{nullptr};
  uint32_t *total_blocknum_{nullptr};

private:
  bool CheckInput();
  void InitInput();
  bool CheckSolvable();
};

bool L2TileSolver::CheckInput() {
  if (input_.l2_vars == nullptr) {
    ATT_LOG("Input l2var is null");
    return false;
  }
  if (input_.size == 0 || input_.core_num == 0 || input_.l2_size == 0) {
    ATT_LOG("Exist input 0, please check size, core_num and l2_size");
    return false;
  }
  for (uint32_t i = 0; i < input_.size; i++) {
    auto var = input_.l2_vars[i];
    if (var.align == 0 || var.base_val == 0 || var.max_value == 0) {
      ATT_LOG("Input [" + std::to_string(i) + "] exists 0");
      return false;
    }
  }
  return true;
}

bool L2TileSolver::CheckSolvable() {
  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l2_vars[i];
    var.value = var.align;
  }
  if (GetL2Use() > input_.l2_size) {
    ATT_LOG("No solution, l2 size is too small");
    return false;
  }
  return true;
}

void L2TileSolver::InitInput() {
  uint32_t init_value = 0;
  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l2_vars[i];
    var.max_value = CeilDivision(var.max_value, var.align) * var.align;
    init_value = var.max_value > init_value ? var.max_value : init_value;
  }
  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l2_vars[i];
    var.value = init_value;
  }
}

bool L2TileSolver::Run() {
  if (!CheckInput()) {
    ATT_LOG("Check input failed");
    return false;
  }
  if (!CheckSolvable()) {
    ATT_LOG("Check Solvable failed");
    return false;
  }
  InitInput();
  uint32_t core_num = input_.core_num;
  uint32_t l2_size = input_.l2_size;
  blocknum_per_tile_ = new(std::nothrow) uint32_t[input_.size];
  size_per_tile_ = new(std::nothrow) uint32_t[input_.size];
  tilenum_ = new(std::nothrow) uint32_t[input_.size];
  total_blocknum_ = new(std::nothrow) uint32_t[input_.size];

  while (GetL2Use() > l2_size) {
    for (uint32_t i = 0; i < input_.size; i++) {
      auto &var = input_.l2_vars[i];
      var.value = (var.align < var.value) ? (var.value - var.align) : var.align;
    }
  }

  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l2_vars[i];
    blocknum_per_tile_[i] = CeilDivision(var.value, var.base_val);
    size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;
    tilenum_[i] = CeilDivision(var.max_value, size_per_tile_[i]);
    total_blocknum_[i] = CeilDivision(var.max_value, var.base_val);
    used_corenum_ *= blocknum_per_tile_[i];
  }

  used_corenum_ = std::min(used_corenum_, core_num);
  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l2_vars[i];
    if (blocknum_per_tile_[i] == 1) {
      continue;
    }
    while (IsClash(i)) {
      blocknum_per_tile_[i] -= 1;
      size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;
      tilenum_[i] = CeilDivision(var.max_value, size_per_tile_[i]);
      uint32_t tmp_corenum = 1;
      for (uint32_t j = 0; j < input_.size; j++) {
        tmp_corenum *= blocknum_per_tile_[j];
      }
      used_corenum_ = std::min(core_num, tmp_corenum);
    }
  }

  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l2_vars[i];
    if (var.max_value <= size_per_tile_[i]) {
      tilenum_[i] = 1;
      blocknum_per_tile_[i] = CeilDivision(var.max_value, var.base_val);
      size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;
    }
  }
  return true;
}
}  // namespace att
#include <cstdint>
#include <iostream>

#define Max(a, b) ((double)(a) > (double)(b) ? (a) : (b))
#define Min(a, b) ((double)(a) < (double)(b) ? (a) : (b))
#define Log(a) (log((double)(a)))
#define MAX_SOLUTION 50
namespace optiling {
enum class Locality
{
    GLOBALVALID = 0,
    LOCALVALID = 1,
    CROSSREGION = 2,
    INVALID = 3,
    ALTERNATIVE = 4,
    REJECT = 5,
};

enum class TunePriority
{
    HARMLESS = 0,
    DILATED = 1,
    NORMAL = 2,
    OTHER = 3,
    TABU = 4,
    REFUSE = 5,
};

enum class FuncInfo
{
    LEQ = 0,
    BUFFER = 1,
};

enum class UpdateDirection
{
    POSITIVE = 0,
    NONE = 1,
    NEGATIVE = 2,
};

struct UpdateInfo
{
    int32_t idx{0};
    uint64_t thres{0u};
    UpdateDirection update_direction{UpdateDirection::NONE};
    double init_obj{0};
    double init_cons{0};
    UpdateInfo(int32_t idx, uint64_t thres, UpdateDirection direction, double obj = 0, double cons = 0) : idx(idx), thres(thres), update_direction(direction), init_obj(obj), init_cons(cons) {}
};

struct Node
{
    uint64_t value{0u};
    bool searched{false};
    Node *next_val{nullptr};
    Node *next_var{nullptr};
    Node *next_node{nullptr};
    explicit Node(uint64_t val) : value(val) {}
};

class VisitedNode
{
public:
    explicit VisitedNode(int32_t var_num) : depth(var_num)
    {
        head = new Node(0);
        #ifdef DEBUG
        if (head == nullptr) {
            ATT_LOG("Create head failed!");
        }
        #endif
        tail = head;
    }
    ~VisitedNode()
    {
        Node *temp;
        Node *cur = head;
        while (cur != nullptr)
        {
            temp = cur;
            cur = cur->next_node;
            delete temp;
        }
    }
    Node *GetVarVal(uint64_t *vars);

private:
    int32_t depth{0};
    Node *head{nullptr};
    Node *tail{nullptr};
};

struct SolverInput
{
    int32_t var_num{0};
    int32_t leq_num{0};
    uint64_t *upper_bound{nullptr};
    uint64_t *lower_bound{nullptr};
    uint64_t *cur_vars{nullptr};
    bool *update_last{nullptr};
};

struct SolverConfig
{
    uint64_t top_num{5u};
    uint64_t search_length{1u};
    uint64_t iterations{500u};
    bool simple_ver{false};
    bool get_log{true};
    double momentum_factor{0.9f};
};

class VarVal
{
public:
    ~VarVal()
    {
        delete[] vars_;
    }
    void GetVarInfo(double &obj, double &cons) const;
    void GetVars(uint64_t *vars);
    bool SetVarVal(int32_t var_num, double obj, double cons, uint64_t *varval);

private:
    int32_t var_num_{0};
    double obj_{0};
    double cons_{0};
    uint64_t *vars_{nullptr};
};

class Result
{
public:
    ~Result()
    {
        for (int32_t i = 0; i < solution_num_; i++)
        {
            delete solution_[i];
        }
        delete[] solution_;
    }
    bool SetResult(int32_t top_num, int32_t var_num);
    bool AddVarVal(uint64_t *vars, double obj, double cons);
    bool GetResult(int32_t &solution_num, uint64_t *solution);

private:
    int32_t top_n_{0};
    int32_t var_num_{0};
    int32_t solution_num_{0};
    VarVal **solution_{nullptr};
};

struct VarInfo
{
    int32_t var_num{0};
    int32_t chosen_var_idx{-1};
    uint64_t *upper_bound{nullptr};
    uint64_t *lower_bound{nullptr};
    uint64_t *history_vars{nullptr};
    uint64_t *rec_vars{nullptr};
    uint64_t *cur_vars{nullptr};
    uint64_t *target_val{nullptr};
    bool *update_last{nullptr};
    ~VarInfo()
    {
        delete[] upper_bound;
        delete[] lower_bound;
        delete[] history_vars;
        delete[] rec_vars;
        delete[] cur_vars;
        delete[] target_val;
        delete[] update_last;
    }
};

struct ConsInfo
{
    int32_t leq_num{0};
    double *leqs{nullptr};
    ~ConsInfo()
    {
        delete[] leqs;
    }
};

struct Momentum
{
    double *momentum{nullptr};
    double *cur_value{nullptr};
    bool *is_valid{nullptr};
    ~Momentum()
    {
        delete[] momentum;
        delete[] cur_value;
        delete[] is_valid;
    }
};

class GeneralSolver
{
public:
    explicit GeneralSolver(const SolverConfig &config)
    {
        solver_config_ = config;
    }
    ~GeneralSolver()
    {
        delete var_info_;
        delete cons_info_;
        delete momentum_info_;
        delete visited_node_;
        delete result_;
    }

    bool Init(const SolverInput &input);
    bool Run(int32_t &solution_num, uint64_t *solutions);

    int32_t GetVarNum() const;
    bool SetCurVars(uint64_t *vars);
    bool SetUpperBound(uint64_t *upper_bound);
    bool SetLowerBound(uint64_t *lower_bound);

    double GetFuncVal(uint64_t *vars, FuncInfo func_info);
    UpdateDirection GetDescent(uint64_t *vars, int32_t idx, FuncInfo func_info);

    virtual void MapVarVal(uint64_t *vars, TilingData& tiling_data) = 0;
    virtual double GetObj(uint64_t *vars) = 0;
    virtual double GetBuffCost(uint64_t *vars) = 0;
    virtual double GetLeqCost(uint64_t *vars) = 0;
    virtual bool CheckLocalValid(double *leqs, int32_t idx) = 0;
    virtual void UpdateLeqs(uint64_t *vars, int32_t idx, double *leqs) = 0;

private:
    bool SetVarInfo(const SolverInput &input);
    bool SetConsInfo(int32_t leq_num);
    bool SetMomentum(int32_t var_num);
    bool SetResult(int32_t top_num, int32_t var_num);

    bool SetSolverInput(const SolverInput &input);
    bool SearchVars(uint64_t *vars) const;
    bool UpdateCurVarVal(uint64_t value, int32_t idx);

    Locality GetLocality(int32_t idx, UpdateDirection update_direction);
    bool GetCoarseLoc(const UpdateInfo *update_info, uint64_t &step, Locality &cur_locality);
    bool GetFineLoc(const UpdateInfo *update_info, uint64_t &step, Locality &cur_locality);
    bool GetPeerLoc(const UpdateInfo *update_info, Locality &cur_locality);
    bool LocateLoc(const UpdateInfo *update_info, uint64_t &step, Locality &cur_locality, Locality &best_locality);
    bool TryLocate(int32_t idx, double init_obj, Locality &best_locality);

    TunePriority GetTunePriority(int32_t idx, double rec_obj, double &cur_obj);
    bool SearchLoc(const UpdateInfo *update_info, uint64_t &step, double &cur_obj, TunePriority &cur_priority);
    bool GetHarmlessLoc(const UpdateInfo *update_info, uint64_t &step, double &cur_obj);
    bool GetDilatedLoc(const UpdateInfo *update_info, uint64_t &step);
    bool TuneLoc(const UpdateInfo *update_info, double cur_obj, uint64_t &step, TunePriority &cur_priority, TunePriority &best_priority);
    bool TryTune(int32_t idx, UpdateDirection update_direction, double init_obj, double init_cons, TunePriority &best_priority);

    bool CheckValid() const;
    void ResetMomentum();
    void UpdateMomentum(int32_t idx, double update_value, Locality cur_locality, Locality &best_locality);
    void UpdateMomentum(int32_t idx, double update_value, TunePriority cur_priority, TunePriority &best_priority);
    bool GetBestChoice();
    bool UpdateBestVar();

    void Initialize(int32_t iter);
    bool LocateRegion();
    bool FineTune();
    bool RecordBestVarVal(double obj);
    bool is_feasible_{false};
    bool has_feasible_{false};

    SolverConfig solver_config_;
    Result *result_{nullptr};
    VarInfo *var_info_{nullptr};
    ConsInfo *cons_info_{nullptr};
    Momentum *momentum_info_{nullptr};
    VisitedNode *visited_node_{nullptr};
};

inline int32_t SMAX(int32_t a, int32_t b)
{
    return (a > b) ? a : b;
}

inline uint64_t SMAX(uint64_t a, uint64_t b)
{
    return (a > b) ? a : b;
}

inline int32_t SMIN(int32_t a, int32_t b)
{
    return (a < b) ? a : b;
}

inline uint64_t SMIN(uint64_t a, uint64_t b)
{
    return (a < b) ? a : b;
}

inline bool IsEqual(double a, double b)
{
    const double epsilon = 0.001;
    double abs = (a > b) ? (a - b) : (b - a);
    return abs < epsilon;
}

inline int32_t GetValue(UpdateDirection update_direction)
{
    const int32_t positive = 1;
    const int32_t none = 0;
    const int32_t negative = -1;
    if (update_direction == UpdateDirection::POSITIVE) {
        return positive;
    } else if (update_direction == UpdateDirection::NEGATIVE) {
        return negative;
    }
    return none;
}

inline uint64_t Bound(uint64_t upper_bound, uint64_t lower_bound, uint64_t val, uint64_t step, UpdateDirection direction)
{
    if (direction == UpdateDirection::POSITIVE)
    {
        return (step + val > upper_bound) ? upper_bound : (step + val);
    }
    return (step > val) ? lower_bound : ((val - step < lower_bound) ? lower_bound : (val - step));
}

void VarVal::GetVarInfo(double &obj, double &cons) const
{
    obj = obj_;
    cons = cons_;
}

void VarVal::GetVars(uint64_t *vars)
{
    for (int32_t i = 0; i < var_num_; i++)
    {
        vars[i] = vars_[i];
    }
}

bool VarVal::SetVarVal(int32_t var_num, double obj, double cons, uint64_t *varval)
{
    if (var_num > 0)
    {
        var_num_ = var_num;
        obj_ = obj;
        cons_ = cons;
        vars_ = new uint64_t[var_num];
        if (vars_ == nullptr) {
            return false;
        }
        for (int32_t i = 0; i < var_num; i++)
        {
            vars_[i] = varval[i];
        }
        return true;
    }
    return false;
}

Node *VisitedNode::GetVarVal(uint64_t *vars)
{
    Node *cur = head;
    Node *new_node;
    for (int32_t i = 0; i < depth; i++)
    {
        if (!cur->next_var)
        {
            new_node = new Node(vars[i]);
            if (new_node != nullptr) {
                cur->next_var = new_node;
                tail->next_node = new_node;
                tail = tail->next_node;
            }
        }
        cur = cur->next_var;
        while (cur->next_val != nullptr)
        {
            if (cur->value == vars[i])
            {
                break;
            }
            cur = cur->next_val;
        }
        if (cur->value != vars[i])
        {
            new_node = new Node(vars[i]);
            cur->next_val = new_node;
            tail->next_node = new_node;
            tail = tail->next_node;
            cur = new_node;
        }
    }
    return cur;
}

bool Result::SetResult(int32_t top_num, int32_t var_num)
{
    if (top_num > 0)
    {
        solution_num_ = 0;
        top_n_ = top_num;
        var_num_ = var_num;
        solution_ = new VarVal *[top_num];
        return true;
    }
    return false;
}

bool Result::AddVarVal(uint64_t *vars, double obj, double cons)
{
    #ifdef DEBUG
    if (rec_num > MAX_SOLUTION) {
        ATT_LOG("Too much solutions!");
    }
    #endif
    int32_t rec_num = solution_num_;
    VarVal *new_vars = new VarVal();
    VarVal **temp = new VarVal *[rec_num];

    solution_num_ = SMIN(solution_num_ + 1, top_n_);

    for (int32_t i = 0; i < rec_num; i++)
    {
        temp[i] = solution_[i];
    }

    if (!new_vars->SetVarVal(var_num_, obj, cons, vars))
    {
        return false;
    }

    int32_t cnt_num = 0;
    int32_t temp_idx = 0;
    double cur_obj;
    double cur_cons;
    bool has_add = false;

    /*
     temp: 最大容量为top_n的备选可行解集
     先将solution_复制到temp中
     然后比较new_vars的目标值与temp中元素的目标值
     自小到大地将可行解填入solution_
    */
    while ((cnt_num < solution_num_) && (temp_idx < rec_num))
    {
        temp[temp_idx]->GetVarInfo(cur_obj, cur_cons);
        if (!has_add && (obj < cur_obj || (IsEqual(obj, cur_obj) && cons < cur_cons)))
        {
            has_add = true;
            solution_[cnt_num++] = new_vars;
        }
        else
        {
            solution_[cnt_num++] = temp[temp_idx++];
        }
    }

    if ((!has_add) && (cnt_num < solution_num_))
    {
        solution_[cnt_num++] = new_vars;
    }

    for (int32_t i = 0; i < rec_num; i++)
    {
        temp[i] = nullptr;
    }
    delete[] temp;

    return cnt_num == solution_num_;
}

bool Result::GetResult(int32_t &solution_num, uint64_t *solution)
{
    for (int32_t i = 0; i < solution_num_; i++)
    {
        solution_[i]->GetVars(solution + i * var_num_);
    }
    solution_num = solution_num_;
    return true;
}

double GeneralSolver::GetFuncVal(uint64_t *vars, FuncInfo func_info)
{
    if (func_info == FuncInfo::BUFFER)
    {
        return GetBuffCost(vars);
    }
    else if (func_info == FuncInfo::LEQ)
    {
        return GetLeqCost(vars);
    }
    return 0;
}

UpdateDirection GeneralSolver::GetDescent(uint64_t *vars, int32_t idx, FuncInfo func_info)
{
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    uint64_t rec = vars[idx];
    double cur_val = GetFuncVal(vars, func_info);
    if (vars[idx] + 1 <= var_info_->upper_bound[idx])
    {
        vars[idx] += 1;
        double next_val = GetFuncVal(vars, func_info);
        vars[idx] -= 1;
        if (!IsEqual(cur_val, next_val))
        {
            return (cur_val > next_val) ? UpdateDirection::POSITIVE : UpdateDirection::NEGATIVE;
        }
    }
    if (vars[idx] >= var_info_->lower_bound[idx] + 1)
    {
        vars[idx] -= 1;
        double pre_val = GetFuncVal(vars, func_info);
        vars[idx] += 1;
        if (!IsEqual(cur_val, pre_val))
        {
            return (pre_val > cur_val) ? UpdateDirection::POSITIVE : UpdateDirection::NEGATIVE;
        }
    }
    return UpdateDirection::NONE;
}

bool GeneralSolver::SetVarInfo(const SolverInput &input)
{
    if (input.var_num > 0)
    {
        var_info_ = new VarInfo();
        var_info_->var_num = input.var_num;
        var_info_->upper_bound = new uint64_t[input.var_num];
        var_info_->lower_bound = new uint64_t[input.var_num];
        var_info_->history_vars = new uint64_t[input.var_num];
        var_info_->rec_vars = new uint64_t[input.var_num];
        var_info_->cur_vars = new uint64_t[input.var_num];
        var_info_->target_val = new uint64_t[input.var_num];
        var_info_->update_last = new bool[input.var_num];
        SetCurVars(input.cur_vars);
        SetUpperBound(input.upper_bound);
        SetLowerBound(input.lower_bound);
        return true;
    }
    return false;
}

bool GeneralSolver::SetConsInfo(int32_t leq_num)
{
    if (leq_num > 0)
    {
        cons_info_ = new ConsInfo();
        cons_info_->leq_num = leq_num;
        cons_info_->leqs = new double[leq_num];
        return true;
    }
    return false;
}

bool GeneralSolver::SetMomentum(int32_t var_num)
{
    if (var_num > 0)
    {
        momentum_info_ = new Momentum();
        momentum_info_->momentum = new double[var_num];
        momentum_info_->cur_value = new double[var_num];
        momentum_info_->is_valid = new bool[var_num];
        return true;
    }
    return false;
}

bool GeneralSolver::SetSolverInput(const SolverInput &input)
{
    if (input.var_num <= 0)
    {
        return false;
    }
    visited_node_ = new VisitedNode(input.var_num);
    if (SetVarInfo(input) && SetConsInfo(input.leq_num) && SetMomentum(input.var_num))
    {
        for (int32_t i = 0; i < var_info_->var_num; i++)
        {
            var_info_->update_last[i] = input.update_last[i];
        }
        return true;
    }
    return false;
}

bool GeneralSolver::Init(const SolverInput &input)
{
    result_ = new Result();
    if (!SetSolverInput(input))
    {
        return false;
    }
    if (!result_->SetResult(solver_config_.top_num, input.var_num))
    {
        return false;
    }
    return true;
}

bool GeneralSolver::SetCurVars(uint64_t *vars)
{
    for (int32_t i = 0; i < var_info_->var_num; i++)
    {
        var_info_->cur_vars[i] = vars[i];
    }
    return true;
}

bool GeneralSolver::SetUpperBound(uint64_t *upper_bound)
{
    for (int32_t i = 0; i < var_info_->var_num; i++)
    {
        var_info_->upper_bound[i] = upper_bound[i];
    }
    return true;
}

bool GeneralSolver::SetLowerBound(uint64_t *lower_bound)
{
    for (int32_t i = 0; i < var_info_->var_num; i++)
    {
        var_info_->lower_bound[i] = lower_bound[i];
    }
    return true;
}

bool GeneralSolver::UpdateCurVarVal(uint64_t value, int32_t idx)
{
    var_info_->cur_vars[idx] = value;
    UpdateLeqs(var_info_->cur_vars, idx, cons_info_->leqs);
    return true;
}

bool GeneralSolver::SearchVars(uint64_t *vars) const
{
    Node *cur_node = visited_node_->GetVarVal(vars);
    if (cur_node != nullptr) {
        return cur_node->searched;
    }
    return false;
}

bool GeneralSolver::CheckValid() const
{
    for (int32_t i = 0; i < cons_info_->leq_num; i++)
    {
        if (cons_info_->leqs[i] > 0)
        {
            return false;
        }
    }
    return true;
}

void GeneralSolver::ResetMomentum()
{
    for (int32_t i = 0; i < var_info_->var_num; i++)
    {
        momentum_info_->is_valid[i] = false;
    }
}

void GeneralSolver::Initialize(int32_t iter)
{
    var_info_->chosen_var_idx = -1;
    UpdateLeqs(var_info_->cur_vars, -1, cons_info_->leqs);
    is_feasible_ = CheckValid();
    has_feasible_ = has_feasible_ || is_feasible_;
    for (int32_t i = 0; i < var_info_->var_num; i++)
    {
        var_info_->history_vars[i] = (iter == 1) ? (var_info_->cur_vars[i]) : (var_info_->rec_vars[i]);
        var_info_->rec_vars[i] = var_info_->cur_vars[i];
    }
}

Locality GeneralSolver::GetLocality(int32_t idx, UpdateDirection update_direction)
{
    UpdateDirection cur_direction = GetDescent(var_info_->cur_vars, idx, FuncInfo::LEQ);
    if (CheckValid())
    {
        return Locality::GLOBALVALID;
    }
    else if (CheckLocalValid(cons_info_->leqs, idx))
    {
        return Locality::LOCALVALID;
    }
    else if (GetValue(update_direction) * GetValue(cur_direction) < 0)
    {
        return (var_info_->cur_vars[idx] != var_info_->history_vars[idx]) ? Locality::CROSSREGION : Locality::REJECT;
    }
    return Locality::INVALID;
}

bool GeneralSolver::GetCoarseLoc(const UpdateInfo *update_info, uint64_t &step, Locality &cur_locality)
{
    uint64_t update_value;

    int32_t idx = update_info->idx;
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    uint64_t thres = update_info->thres;
    UpdateDirection update_direction = update_info->update_direction;
    do
    {
        step = (step == 0) ? 1 : (step << 1);
        update_value = Bound(var_info_->upper_bound[idx], var_info_->lower_bound[idx], var_info_->rec_vars[idx], step, update_direction);
        UpdateCurVarVal(update_value, idx);
        cur_locality = GetLocality(idx, update_direction);
        var_info_->cur_vars[idx] = var_info_->rec_vars[idx];
        if (cur_locality <= Locality::CROSSREGION)
        {
            step = ((cur_locality == Locality::CROSSREGION) && (step != 1)) ? (step >> 1) : step;
            break;
        }
    } while (step < thres);
    update_value = Bound(var_info_->upper_bound[idx], var_info_->lower_bound[idx], var_info_->rec_vars[idx], step, update_direction);
    UpdateCurVarVal(update_value, idx);
    return thres != 0;
}

bool GeneralSolver::GetFineLoc(const UpdateInfo *update_info, uint64_t &step, Locality &cur_locality)
{
    uint64_t update_value;
    Locality rec_locality;

    int32_t idx = update_info->idx;
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    UpdateDirection update_direction = update_info->update_direction;
    if (GetLocality(idx, update_direction) <= Locality::LOCALVALID)
    {
        while (step > 1)
        {
            step >>= 1;
            update_value = var_info_->cur_vars[idx] - GetValue(update_direction) * step;
            UpdateCurVarVal(update_value, idx);
            rec_locality = GetLocality(idx, update_direction);
            if (rec_locality > Locality::CROSSREGION) {
                update_value = var_info_->cur_vars[idx] + GetValue(update_direction) * step;
            } else {
                update_value = var_info_->cur_vars[idx];
            }
            UpdateCurVarVal(update_value, idx);
        }
        cur_locality = GetLocality(idx, update_direction);
    }
    return true;
}

bool GeneralSolver::GetPeerLoc(const UpdateInfo *update_info, Locality &cur_locality)
{
    uint64_t left_value;
    uint64_t right_value;
    uint64_t mid_value;
    Locality rec_locality;

    int32_t idx = update_info->idx;
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    uint64_t rec_value = var_info_->cur_vars[idx];
    UpdateDirection update_direction = update_info->update_direction;
    UpdateCurVarVal((update_direction == UpdateDirection::NEGATIVE) ? var_info_->lower_bound[idx] : var_info_->upper_bound[idx], idx);
    rec_locality = GetLocality(idx, update_direction);
    if (rec_locality <= Locality::LOCALVALID)
    {
        var_info_->cur_vars[idx] = rec_value;
    }
    else
    {
        left_value = (update_direction == UpdateDirection::POSITIVE) ? (rec_value + 1) : 1;
        right_value = (update_direction == UpdateDirection::POSITIVE) ? (var_info_->upper_bound[idx]) : (rec_value - var_info_->lower_bound[idx]);
        while (left_value < right_value)
        {
            mid_value = (left_value + right_value) >> 1;
            UpdateCurVarVal(mid_value, idx);
            rec_locality = GetLocality(idx, update_direction);
            if (rec_locality > Locality::LOCALVALID)
            {
                left_value = mid_value + 1;
            }
            else
            {
                right_value = mid_value;
            }
        }
        var_info_->cur_vars[idx] = left_value;
        cur_locality = Locality::ALTERNATIVE;
    }
    return true;
}

void GeneralSolver::UpdateMomentum(int32_t idx, double update_value, Locality cur_locality, Locality &best_locality)
{
    double cur_obj;
    if (!SearchVars(var_info_->cur_vars))
    {
        if (cur_locality < best_locality)
        {
            ResetMomentum();
            best_locality = cur_locality;
        }
        if (cur_locality == best_locality)
        {
            var_info_->target_val[idx] = var_info_->cur_vars[idx];
            momentum_info_->is_valid[idx] = true;
            momentum_info_->cur_value[idx] = update_value;
        }
    }
}

bool GeneralSolver::GetBestChoice()
{
    bool better_choice;
    bool make_sense;
    double cur_value = 0.0;
    bool has_chosen = false;
    double cur_momentum;
    for (int32_t idx = 0; idx < var_info_->var_num; idx++)
    {
        if (momentum_info_->is_valid[idx])
        {
            momentum_info_->momentum[idx] *= solver_config_.momentum_factor;
            momentum_info_->momentum[idx] += momentum_info_->cur_value[idx] * (1 - solver_config_.momentum_factor);
            better_choice = !has_chosen || momentum_info_->momentum[idx] > cur_value;
            make_sense = var_info_->cur_vars[idx] != var_info_->target_val[idx];
            if (better_choice && make_sense)
            {
                var_info_->chosen_var_idx = idx;
                has_chosen = true;
                cur_value = momentum_info_->momentum[idx];
            }
        }
    }
    return var_info_->chosen_var_idx != -1;
}

bool GeneralSolver::UpdateBestVar()
{
    for (int32_t idx = 0; idx < var_info_->var_num; idx++)
    {
        if (var_info_->chosen_var_idx == idx)
        {
            var_info_->cur_vars[idx] = var_info_->target_val[idx];
        }
        else
        {
            momentum_info_->momentum[idx] = 0;
        }
        momentum_info_->is_valid[idx] = false;
    }
    UpdateLeqs(var_info_->cur_vars, -1, cons_info_->leqs);
    return true;
}

bool GeneralSolver::LocateLoc(const UpdateInfo *update_info, uint64_t &step, Locality &cur_locality, Locality &best_locality)
{
    int32_t idx = update_info->idx;
    double init_obj = update_info->init_obj;
    if (cur_locality <= best_locality)
    {
        GetFineLoc(update_info, step, cur_locality);
        if (!solver_config_.simple_ver && SearchVars(var_info_->cur_vars))
        {
            GetPeerLoc(update_info, cur_locality);
        }
        double update_value = init_obj - GetObj(var_info_->cur_vars);
        UpdateMomentum(idx, update_value, cur_locality, best_locality);
        return true;
    }
    return false;
}

bool GeneralSolver::TryLocate(int32_t idx, double init_obj, Locality &best_locality)
{
    Locality cur_locality;
    uint64_t step = 0;
    UpdateDirection update_direction = GetDescent(var_info_->cur_vars, idx, FuncInfo::LEQ);
    if (update_direction != UpdateDirection::NONE)
    {
        uint64_t neg_thres = var_info_->cur_vars[idx] - var_info_->lower_bound[idx];
        uint64_t pos_thres = var_info_->upper_bound[idx] - var_info_->cur_vars[idx];
        uint64_t thres = (update_direction == UpdateDirection::POSITIVE) ? pos_thres : neg_thres;
        UpdateInfo *update_info = new UpdateInfo(idx, thres, update_direction, init_obj);
        if (GetCoarseLoc(update_info, step, cur_locality))
        {
            if (!LocateLoc(update_info, step, cur_locality, best_locality))
            {
                return false;
            }
            UpdateCurVarVal(var_info_->rec_vars[idx], idx);
        }
        delete update_info;
    }
    return true;
}

bool GeneralSolver::LocateRegion()
{
    Locality best_locality = Locality::REJECT;
    double init_obj = GetObj(var_info_->cur_vars);
    for (int32_t idx = 0; idx < var_info_->var_num; idx++)
    {
        if (!var_info_->update_last[idx])
        {
            TryLocate(idx, init_obj, best_locality);
        }
    }
    if (has_feasible_ || best_locality == Locality::REJECT)
    {
        for (int32_t idx = 0; idx < var_info_->var_num; idx++)
        {
            if (var_info_->update_last[idx])
            {
                TryLocate(idx, init_obj, best_locality);
            }
        }
    }
    if (best_locality == Locality::REJECT || !GetBestChoice())
    {
        return false;
    }
    UpdateBestVar();
    return true;
}

TunePriority GeneralSolver::GetTunePriority(int32_t idx, double rec_obj, double &cur_obj)
{
    cur_obj = GetObj(var_info_->cur_vars);
    int32_t last_update = var_info_->rec_vars[idx] - var_info_->history_vars[idx];
    int32_t next_update = var_info_->cur_vars[idx] - var_info_->rec_vars[idx];
    if (last_update * next_update < 0)
    {
        return TunePriority::TABU;
    }
    else if (cur_obj <= rec_obj)
    {
        if (CheckLocalValid(cons_info_->leqs, idx))
        {
            return (cur_obj < rec_obj) ? TunePriority::HARMLESS : TunePriority::DILATED;
        }
        else
        {
            return (cur_obj < rec_obj) ? TunePriority::NORMAL : (solver_config_.simple_ver ? TunePriority::REFUSE : TunePriority::OTHER);
        }
    }
    return solver_config_.simple_ver ? TunePriority::REFUSE : TunePriority::OTHER;
}

bool GeneralSolver::SearchLoc(const UpdateInfo *update_info, uint64_t &step, double &cur_obj, TunePriority &cur_priority)
{
    TunePriority rec_priority;
    int32_t idx = update_info->idx;
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    uint64_t thres = update_info->thres;
    UpdateDirection update_direction = update_info->update_direction;
    double init_obj = update_info->init_obj;
    while (step < SMIN(thres, solver_config_.search_length))
    {
        step++;
        UpdateCurVarVal(var_info_->rec_vars[idx] + GetValue(update_direction) * step, idx);
        rec_priority = GetTunePriority(idx, init_obj, cur_obj);
        if (rec_priority <= cur_priority)
        {
            cur_priority = rec_priority;
            break;
        }
    }
    UpdateCurVarVal(var_info_->rec_vars[idx], idx);
    return rec_priority == cur_priority;
}

bool GeneralSolver::GetHarmlessLoc(const UpdateInfo *update_info, uint64_t &step, double &cur_obj)
{
    double rec_obj;
    int32_t update_value;
    TunePriority rec_priority;
    int32_t idx = update_info->idx;
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    uint64_t thres = update_info->thres;
    UpdateDirection update_direction = update_info->update_direction;
    var_info_->cur_vars[idx] = var_info_->rec_vars[idx];
    while (step < thres)
    {
        step = solver_config_.simple_ver ? (step == 0 ? 1 : (step << 1)) : (step + 1);
        update_value = Bound(var_info_->upper_bound[idx], var_info_->lower_bound[idx], var_info_->rec_vars[idx], step, update_direction);
        UpdateCurVarVal(update_value, idx);
        rec_priority = GetTunePriority(idx, cur_obj, rec_obj);
        if (rec_priority != TunePriority::HARMLESS)
        {
            step = solver_config_.simple_ver ? (step >> 1) : (step - 1);
            break;
        }
        cur_obj = rec_obj;
    }
    return true;
}

bool GeneralSolver::GetDilatedLoc(const UpdateInfo *update_info, uint64_t &step)
{
    int32_t idx = update_info->idx;
    #ifdef DEBUG
    if ((idx < 0) || (idx >= var_info_->var_num)) {
        ATT_LOG("idx illegal!");
    }
    #endif
    uint64_t update_value;
    uint64_t thres = update_info->thres;
    UpdateDirection update_direction = update_info->update_direction;
    double cur_obj;
    double cur_cons;
    double init_obj = update_info->init_obj;
    double init_cons = update_info->init_cons;
    double pre_cons = init_cons;
    while (step < thres)
    {
        step = solver_config_.simple_ver ? (step == 0 ? 1 : (step << 1)) : (step + 1);
        update_value = Bound(var_info_->upper_bound[idx], var_info_->lower_bound[idx], var_info_->rec_vars[idx], step, update_direction);
        UpdateCurVarVal(update_value, idx);
        cur_obj = GetObj(var_info_->cur_vars);
        cur_cons = GetBuffCost(var_info_->cur_vars);
        if (!CheckLocalValid(cons_info_->leqs, idx) || (!IsEqual(init_obj, cur_obj)) || (cur_cons > pre_cons))
        {
            step = solver_config_.simple_ver ? (step >> 1) : (step - 1);
            break;
        }
        pre_cons = cur_cons;
    }
    return true;
}

void GeneralSolver::UpdateMomentum(int32_t idx, double update_value, TunePriority cur_priority, TunePriority &best_priority)
{
    if (!SearchVars(var_info_->cur_vars))
    {
        if (cur_priority < best_priority)
        {
            ResetMomentum();
            best_priority = cur_priority;
        }
        if (cur_priority == best_priority)
        {
            if (update_value > momentum_info_->cur_value[idx] || !momentum_info_->is_valid[idx])
            {
                var_info_->target_val[idx] = var_info_->cur_vars[idx];
                momentum_info_->is_valid[idx] = true;
                momentum_info_->cur_value[idx] = update_value;
            }
        }
    }
}

bool GeneralSolver::TuneLoc(const UpdateInfo *update_info, double cur_obj, uint64_t &step, TunePriority &cur_priority, TunePriority &best_priority)
{
    if (cur_priority <= best_priority)
    {
        uint64_t update_value;
        int32_t idx = update_info->idx;
        #ifdef DEBUG
        if ((idx < 0) || (idx >= var_info_->var_num)) {
            ATT_LOG("idx illegal!");
        }
        #endif
        UpdateDirection update_direction = update_info->update_direction;
        double init_obj = update_info->init_obj;
        double init_cons = update_info->init_cons;
        if (cur_priority == TunePriority::HARMLESS)
        {
            GetHarmlessLoc(update_info, step, cur_obj);
        }
        else if (cur_priority == TunePriority::DILATED)
        {
            UpdateDirection cur_direction = GetDescent(var_info_->cur_vars, idx, FuncInfo::BUFFER);
            if (GetValue(cur_direction) * GetValue(update_direction) >= 0)
            {
                GetDilatedLoc(update_info, step);
            }
            else
            {
                cur_priority = solver_config_.simple_ver ? TunePriority::REFUSE : TunePriority::OTHER;
            }
        }
        update_value = Bound(var_info_->upper_bound[idx], var_info_->lower_bound[idx], var_info_->rec_vars[idx], step, update_direction);
        UpdateCurVarVal(update_value, idx);
        UpdateMomentum(idx, (init_obj - cur_obj), cur_priority, best_priority);
        return true;
    }
    return false;
}

bool GeneralSolver::TryTune(int32_t idx, UpdateDirection update_direction, double init_obj, double init_cons, TunePriority &best_priority)
{
    uint64_t step = 0;
    uint64_t pos_thres = var_info_->upper_bound[idx] - var_info_->cur_vars[idx];
    uint64_t neg_thres = var_info_->cur_vars[idx] - var_info_->lower_bound[idx];
    uint64_t thres = (update_direction == UpdateDirection::POSITIVE) ? pos_thres : neg_thres;
    double cur_obj;
    TunePriority cur_priority = (thres > 0) ? best_priority : TunePriority::REFUSE;
    if (thres > 0)
    {
        UpdateInfo *update_info = new UpdateInfo(idx, thres, update_direction, init_obj, init_cons);
        if (SearchLoc(update_info, step, cur_obj, cur_priority))
        {
            if (!TuneLoc(update_info, cur_obj, step, cur_priority, best_priority))
            {
                return false;
            }
            UpdateCurVarVal(var_info_->rec_vars[idx], idx);
        }
        delete update_info;
    }
    return cur_priority >= TunePriority::NORMAL;
}

bool GeneralSolver::FineTune()
{
    double init_obj = GetObj(var_info_->cur_vars);
    double init_cons = GetBuffCost(var_info_->cur_vars);
    RecordBestVarVal(init_obj);
    TunePriority best_priority = TunePriority::TABU;
    for (int32_t idx = 0; idx < var_info_->var_num; idx++)
    {
        if (TryTune(idx, UpdateDirection::POSITIVE, init_obj, init_cons, best_priority) || !solver_config_.simple_ver)
        {
            TryTune(idx, UpdateDirection::NEGATIVE, init_obj, init_cons, best_priority);
        }
    }
    if (!GetBestChoice())
    {
        return false;
    }
    UpdateBestVar();
    return true;
}

bool GeneralSolver::RecordBestVarVal(double obj)
{
    if (is_feasible_)
    {
        double cons = GetBuffCost(var_info_->cur_vars);
        result_->AddVarVal(var_info_->cur_vars, obj, cons);
        return true;
    }
    return false;
}

bool GeneralSolver::Run(int32_t &solution_num, uint64_t *solutions)
{
    uint64_t iter = 1;
    has_feasible_ = false;
    while (iter <= solver_config_.iterations)
    {
        Initialize(iter);
        if (!is_feasible_)
        {
            if (!LocateRegion())
            {
                break;
            }
        }
        else
        {
            if (SearchVars(var_info_->cur_vars))
            {
                break;
            }
            visited_node_->GetVarVal(var_info_->cur_vars)->searched = true;
            if (!FineTune())
            {
                break;
            }
        }
        iter++;
    }
    result_->GetResult(solution_num, solutions);
    return solution_num > 0;
}

int32_t GeneralSolver::GetVarNum() const
{
    return var_info_->var_num;
}
} // namespace optiling

namespace optiling {
using namespace std;
class TilingCaseImpl {
 public:
#ifdef OPEN_TILING_CTX

  virtual Status DoTiling(TilingData &tiling_data, gert::TilingContext *context) = 0;
#else
  virtual Status DoTiling(TilingData &tiling_data) = 0;
#endif
};
using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;
#ifdef OPEN_TILING_CTX
#endif
class case1L0TileSolver : public L0TileSolver {
  public:
    explicit case1L0TileSolver(L0TileInput &input) : L0TileSolver(input) {};
    void SetL1(uint32_t &value) { L1_ = value; }
    void SetL2(uint32_t &value) { L2_ = value; }
    void SetL0A(uint32_t &value) { L0A_ = value; }
    void SetL0B(uint32_t &value) { L0B_ = value; }
    void SetL0C(uint32_t &value) { L0C_ = value; }
    bool CheckBufferUseValid() override;
  private:
    uint32_t L1_;
    uint32_t L2_;
    uint32_t L0A_;
    uint32_t L0B_;
    uint32_t L0C_;
};
bool case1L0TileSolver::CheckBufferUseValid() {
  if ((input_.l0_vars == nullptr) || (0 >= 3)) {
  #ifdef DEBUG
      ATT_LOG("l0_vars is nullptr or overflow");
  #endif
      return false;
   }
  uint32_t basem_size = input_.l0_vars[0].value;
  if ((input_.l0_vars == nullptr) || (1 >= 3)) {
  #ifdef DEBUG
      ATT_LOG("l0_vars is nullptr or overflow");
  #endif
      return false;
   }
  uint32_t basen_size = input_.l0_vars[1].value;
  if ((input_.l0_vars == nullptr) || (2 >= 3)) {
  #ifdef DEBUG
      ATT_LOG("l0_vars is nullptr or overflow");
  #endif
      return false;
   }
  uint32_t basek_size = input_.l0_vars[2].value;
  uint32_t L0A =  (4 * basek_size * basem_size);
  if (L0A > L0A_) {
    return false;
   };
  uint32_t L0B =  (4 * basek_size * basen_size);
  if (L0B > L0B_) {
    return false;
   };
  uint32_t L0C =  (4 * basem_size * basen_size);
  if (L0C > L0C_) {
    return false;
   };
  return true;
}
bool Gencase1L0Solver(TilingData& tiling_data)
{
  L0TileInput l0_input;
  l0_input.l0_vars = new(std::nothrow) L0Var[3];
  l0_input.size = 3;
  l0_input.core_num = tiling_data.get_CORENUM();
  L0Var basem_size;
  basem_size.max_value = tiling_data.get_m_size();
  basem_size.bind_multicore = false;
  basem_size.align = 16;
  basem_size.prompt_align = 16;
  l0_input.l0_vars[0] = basem_size;
  L0Var basen_size;
  basen_size.max_value = tiling_data.get_n_size();
  basen_size.bind_multicore = false;
  basen_size.align = 128;
  basen_size.prompt_align = 128;
  l0_input.l0_vars[1] = basen_size;
  L0Var basek_size;
  basek_size.max_value = tiling_data.get_k_size();
  basek_size.bind_multicore = false;
  basek_size.align = 16;
  basek_size.prompt_align = 128;
  l0_input.l0_vars[2] = basek_size;
  case1L0TileSolver solver(l0_input);
  solver.SetL1(tiling_data.L1);
  solver.SetL2(tiling_data.L2);
  solver.SetL0A(tiling_data.L0A);
  solver.SetL0B(tiling_data.L0B);
  solver.SetL0C(tiling_data.L0C);
  if (!solver.Run()) {
  #ifdef DEBUG
    ATT_LOG("l0 solver run failed");
  #endif
    return false;
  }
  uint32_t *output = solver.GetOutput();
  if ((output == nullptr) || (0 >= 3)) {
  #ifdef DEBUG
      ATT_LOG("output is nullptr or overflow");
  #endif
    return false;
  }
  tiling_data.set_basem_size(output[0]);
  if ((output == nullptr) || (1 >= 3)) {
  #ifdef DEBUG
      ATT_LOG("output is nullptr or overflow");
  #endif
    return false;
  }
  tiling_data.set_basen_size(output[1]);
  if ((output == nullptr) || (2 >= 3)) {
  #ifdef DEBUG
      ATT_LOG("output is nullptr or overflow");
  #endif
    return false;
  }
  tiling_data.set_basek_size(output[2]);
  return true;
}
class case1L2TileSolver : public L2TileSolver {
  public:
    explicit case1L2TileSolver(L2TileInput &input, TilingData &tiling_data) : L2TileSolver(input), tiling_data_(tiling_data) {};
    uint32_t GetL2Use() override;
    bool IsClash(const uint32_t idx) override;
    TilingData tiling_data_;
};
uint32_t case1L2TileSolver::GetL2Use() {
  uint32_t tilem_size = input_.l2_vars[0].value;
  uint32_t tilen_size = input_.l2_vars[1].value;
  uint32_t k_size = tiling_data_.get_k_size();
  uint32_t l2_size = (((tilem_size + tilen_size) * 2 * k_size) + (2 * tilem_size * tilen_size));
  return l2_size;
}
bool case1L2TileSolver::IsClash(const uint32_t idx) {
  if (blocknum_per_tile_[idx] % (used_corenum_ / 2) == 0) {
    return true;
  }
  auto blocknum_tail = total_blocknum_[idx] - (tilenum_[idx] - 1) * blocknum_per_tile_[idx];
  if (blocknum_tail % (used_corenum_ / 2) == 0) {
    return true;
  }
  return false;
}
bool Gencase1L2Solver(TilingData& tiling_data)
{
  L2TileInput l2_input;
  l2_input.l2_vars = new(std::nothrow) L2Var[2];
  l2_input.size = 2;
  l2_input.core_num = tiling_data.get_CORENUM();
  l2_input.l2_size = EMPIRIC_L2_SIZE;
  L2Var tilem_size;
  tilem_size.max_value = tiling_data.get_m_size();
  tilem_size.align = 16;
  tilem_size.base_val = tiling_data.get_basem_size();
  l2_input.l2_vars[0] = tilem_size;
  L2Var tilen_size;
  tilen_size.max_value = tiling_data.get_n_size();
  tilen_size.align = 16;
  tilen_size.base_val = tiling_data.get_basen_size();
  l2_input.l2_vars[1] = tilen_size;
  case1L2TileSolver l2_solver(l2_input, tiling_data);
  if (!l2_solver.Run()) {
  #ifdef DEBUG
    ATT_LOG("l2 solver run failed");
  #endif
    return false;
  }
  uint32_t *output = l2_solver.GetL2Tile();
  if ((output == nullptr) || (0 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("l2_vars is nullptr or overflow")
  #endif
      return false;
  }
  tiling_data.set_tilem_size(output[0]);
  if ((output == nullptr) || (1 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("l2_vars is nullptr or overflow")
  #endif
      return false;
  }
  tiling_data.set_tilen_size(output[1]);
  return true;
}
class GeneralSolvercase1 : public GeneralSolver
{
    public:
        explicit GeneralSolvercase1(const SolverConfig& config, const TilingData& tiling_data) : GeneralSolver(config) {
            basem_size = tiling_data.get_basem_size();
            basen_size = tiling_data.get_basen_size();
            basek_size = tiling_data.get_basek_size();
            tilem_size = tiling_data.get_tilem_size();
            tilen_size = tiling_data.get_tilen_size();
            L1 = tiling_data.get_L1();
            CORENUM = tiling_data.get_CORENUM();
            k_size = tiling_data.get_k_size();
            m_size = tiling_data.get_m_size();
            n_size = tiling_data.get_n_size();
        }

        void MapVarVal(uint64_t* vars, TilingData& tiling_data) override;
        double GetObj(uint64_t* vars) override;
        double GetBuffCost(uint64_t* vars) override;
        double GetLeqCost(uint64_t* vars) override;
        bool CheckLocalValid(double* leqs, int32_t idx) override;
        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;
        void GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data);
    private:
        const uint64_t stepka_size_div_align_idx = 0;
        const uint64_t stepkb_size_base_idx = 1;
        uint64_t basem_size;
        uint64_t basen_size;
        uint64_t basek_size;
        uint64_t tilem_size;
        uint64_t tilen_size;
        uint64_t L1;
        uint64_t CORENUM;
        uint64_t k_size;
        uint64_t m_size;
        uint64_t n_size;
};
double GeneralSolvercase1::GetObj(uint64_t vars[])
{
    double stepka_size_div_align = static_cast<double>(vars[stepka_size_div_align_idx]);
    double stepkb_size_base = static_cast<double>(vars[stepkb_size_base_idx]);
    return Max(Max(((((((double)(1)/(double)(16) * Max(1, (256 / (basen_size))) * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) + 210) * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * pow(2, (-1 * stepkb_size_base)) * stepka_size_div_align / (Max(16, basek_size))) + ((double)(1)/(double)(16) * Max(1, (256 / (Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align))) * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + 210) * Max(1, (tilem_size * tilen_size / (CORENUM * basem_size * basen_size))) * k_size * m_size * n_size / (Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align * tilem_size * tilen_size)), ((double)(1)/(double)(4096) * (k_size * k_size) * Max(1, (tilem_size * tilen_size / (CORENUM * basem_size * basen_size))) * basem_size * basen_size * m_size * n_size / (basek_size * tilem_size * tilen_size))), ((double)(1)/(double)(8) * Max(1, (tilem_size * tilen_size / (CORENUM * basem_size * basen_size))) * basem_size * basen_size * m_size * n_size / (tilem_size * tilen_size)));
}
double GeneralSolvercase1::GetBuffCost(uint64_t vars[])
{
    double stepka_size_div_align = static_cast<double>(vars[stepka_size_div_align_idx]);
    double stepkb_size_base = static_cast<double>(vars[stepkb_size_base_idx]);
    return (Min(0, ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1)) * Min(0, ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1)));
}
double GeneralSolvercase1::GetLeqCost(uint64_t vars[])
{
    double stepka_size_div_align = static_cast<double>(vars[stepka_size_div_align_idx]);
    double stepkb_size_base = static_cast<double>(vars[stepkb_size_base_idx]);
    return ((Max(0, ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1)) * Max(0, ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1))) + (Max(0, ((Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align) - k_size)) * Max(0, ((Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align) - k_size))));
}
bool GeneralSolvercase1::CheckLocalValid(double leqs[], int32_t idx)
{
    if (idx == 0) {
        return leqs[0] <= 0 && leqs[1] <= 0;
    } else if (idx == 1) {
        return leqs[0] <= 0 && leqs[1] <= 0;
    }
    return true;
}

void GeneralSolvercase1::UpdateLeqs(uint64_t vars[], int32_t idx, double leqs[])
{
    double stepka_size_div_align = static_cast<double>(vars[stepka_size_div_align_idx]);
    double stepkb_size_base = static_cast<double>(vars[stepkb_size_base_idx]);
    if (idx == 0) {
        leqs[0] = ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1);
        leqs[1] = ((Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align) - k_size);
    } else if (idx == 1) {
        leqs[0] = ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1);
        leqs[1] = ((Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align) - k_size);
    } else if (idx == -1) {
        leqs[0] = ((4 * Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * basem_size * stepka_size_div_align) + (4 * Max(16, basek_size) * basen_size * pow(2, stepkb_size_base)) - L1);
        leqs[1] = ((Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align) - k_size);
    }
}

void GeneralSolvercase1::MapVarVal(uint64_t* vars, TilingData& tiling_data)
{
    double stepka_size_div_align = static_cast<double>(vars[stepka_size_div_align_idx]);
    double stepkb_size_base = static_cast<double>(vars[stepkb_size_base_idx]);
    tiling_data.set_stepka_size((Max(128, (Max(16, basek_size) * pow(2, stepkb_size_base))) * stepka_size_div_align));
    tiling_data.set_stepkb_size((Max(16, basek_size) * pow(2, stepkb_size_base)));
}

void GeneralSolvercase1::GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data)
{
    if (solution_num > 0) {
        MapVarVal(solution, tiling_data);
    }
}

bool Gencase1GeneralSolver(TilingData& tiling_data)
{
    uint64_t top_num = 5;
    uint64_t search_length = 1;
    uint64_t iterations = 3;
    bool get_log = false;
    bool simple_ver = false;
    double momentum_factor = 0.9;
    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};

    uint64_t basem_size = tiling_data.get_basem_size();
    uint64_t basen_size = tiling_data.get_basen_size();
    uint64_t basek_size = tiling_data.get_basek_size();
    uint64_t tilem_size = tiling_data.get_tilem_size();
    uint64_t tilen_size = tiling_data.get_tilen_size();
    uint64_t L1 = tiling_data.get_L1();
    uint64_t CORENUM = tiling_data.get_CORENUM();
    uint64_t k_size = tiling_data.get_k_size();
    uint64_t m_size = tiling_data.get_m_size();
    uint64_t n_size = tiling_data.get_n_size();
    int32_t num_var = 2;
    int32_t num_leq = 2;
    uint64_t init_vars[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(0)};
    uint64_t upper_bound[num_var] = {static_cast<uint64_t>((k_size / (Max(128, (Max(16, basek_size) * pow(2, (log((16 / (Max(16, basek_size)))) / (log(2))))))))), static_cast<uint64_t>((log((k_size / (Max(16, basek_size)))) / (log(2))))};
    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(0)};
    bool update_last[num_var] = {true, true};
    int32_t solution_num = 0;
    uint64_t* solution = new uint64_t[num_var * top_num];
    SolverInput input = {num_var, num_leq, upper_bound, lower_bound, init_vars, update_last};

    GeneralSolvercase1* solver = new GeneralSolvercase1(cfg, tiling_data);
    if (solver != nullptr) {
        if (solver -> Init(input)) {
            if (solver -> Run(solution_num, solution)) {
                solver -> GetResult(solution_num, solution, tiling_data);
                delete solver;
                delete[] solution;
                return true;
            }
        }
    }
    delete solver;
    delete[] solution;
    return false;
}


class TilingCase1Impl : public TilingCaseImpl {
 public:
#ifdef OPEN_TILING_CTX
  Status DoTiling(TilingData &tiling_data, gert::TilingContext *context) override {
#else
  Status DoTiling(TilingData &tiling_data) override {
#endif
    Gencase1L0Solver(tiling_data);
    Gencase1L2Solver(tiling_data);
    Gencase1GeneralSolver(tiling_data);

#ifdef OPEN_TILING_CTX
#endif
    return SUCCESS;
  }
};
#ifdef OPEN_TILING_CTX
#endif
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
    uint32_t k_size{128};
};
bool case0L0TileSolver::CheckBufferUseValid() {
  if ((input_.l0_vars == nullptr) || (0 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("l0_vars is nullptr or overflow");
  #endif
      return false;
   }
  uint32_t basem_size = input_.l0_vars[0].value;
  if ((input_.l0_vars == nullptr) || (1 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("l0_vars is nullptr or overflow");
  #endif
      return false;
   }
  uint32_t basen_size = input_.l0_vars[1].value;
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
bool Gencase0L0Solver(TilingData& tiling_data)
{
  L0TileInput l0_input;
  l0_input.l0_vars = new(std::nothrow) L0Var[2];
  l0_input.size = 2;
  l0_input.core_num = tiling_data.get_CORENUM();
  L0Var basem_size;
  basem_size.max_value = tiling_data.get_m_size();
  basem_size.bind_multicore = true;
  basem_size.align = 16;
  basem_size.prompt_align = 16;
  l0_input.l0_vars[0] = basem_size;
  L0Var basen_size;
  basen_size.max_value = tiling_data.get_n_size();
  basen_size.bind_multicore = true;
  basen_size.align = 16;
  basen_size.prompt_align = 128;
  l0_input.l0_vars[1] = basen_size;
  case0L0TileSolver solver(l0_input);
  solver.SetL1(tiling_data.L1);
  solver.SetL2(tiling_data.L2);
  solver.SetL0A(tiling_data.L0A);
  solver.SetL0B(tiling_data.L0B);
  solver.SetL0C(tiling_data.L0C);
  solver.SetCORENUM(tiling_data.CORENUM);
  if (!solver.Run()) {
  #ifdef DEBUG
    ATT_LOG("l0 solver run failed");
  #endif
    return false;
  }
  uint32_t *output = solver.GetOutput();
  if ((output == nullptr) || (0 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("output is nullptr or overflow");
  #endif
    return false;
  }
  tiling_data.set_basem_size(output[0]);
  if ((output == nullptr) || (1 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("output is nullptr or overflow");
  #endif
    return false;
  }
  tiling_data.set_basen_size(output[1]);
  return true;
}
class case0L2TileSolver : public L2TileSolver {
  public:
    explicit case0L2TileSolver(L2TileInput &input, TilingData &tiling_data) : L2TileSolver(input), tiling_data_(tiling_data) {};
    uint32_t GetL2Use() override;
    bool IsClash(const uint32_t idx) override;
    uint32_t k_size{128};
    TilingData tiling_data_;
};
uint32_t case0L2TileSolver::GetL2Use() {
  uint32_t tilem_size = input_.l2_vars[0].value;
  uint32_t tilen_size = input_.l2_vars[1].value;
  uint32_t l2_size = (((tilem_size + tilen_size) * 2 * k_size) + (2 * tilem_size * tilen_size));
  return l2_size;
}
bool case0L2TileSolver::IsClash(const uint32_t idx) {
  if (blocknum_per_tile_[idx] % (used_corenum_ / 2) == 0) {
    return true;
  }
  auto blocknum_tail = total_blocknum_[idx] - (tilenum_[idx] - 1) * blocknum_per_tile_[idx];
  if (blocknum_tail % (used_corenum_ / 2) == 0) {
    return true;
  }
  return false;
}
bool Gencase0L2Solver(TilingData& tiling_data)
{
  L2TileInput l2_input;
  l2_input.l2_vars = new(std::nothrow) L2Var[2];
  l2_input.size = 2;
  l2_input.core_num = tiling_data.get_CORENUM();
  l2_input.l2_size = EMPIRIC_L2_SIZE;
  L2Var tilem_size;
  tilem_size.max_value = tiling_data.get_m_size();
  tilem_size.align = 16;
  tilem_size.base_val = tiling_data.get_basem_size();
  l2_input.l2_vars[0] = tilem_size;
  L2Var tilen_size;
  tilen_size.max_value = tiling_data.get_n_size();
  tilen_size.align = 16;
  tilen_size.base_val = tiling_data.get_basen_size();
  l2_input.l2_vars[1] = tilen_size;
  case0L2TileSolver l2_solver(l2_input, tiling_data);
  if (!l2_solver.Run()) {
  #ifdef DEBUG
    ATT_LOG("l2 solver run failed");
  #endif
    return false;
  }
  uint32_t *output = l2_solver.GetL2Tile();
  if ((output == nullptr) || (0 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("l2_vars is nullptr or overflow")
  #endif
      return false;
  }
  tiling_data.set_tilem_size(output[0]);
  if ((output == nullptr) || (1 >= 2)) {
  #ifdef DEBUG
      ATT_LOG("l2_vars is nullptr or overflow")
  #endif
      return false;
  }
  tiling_data.set_tilen_size(output[1]);
  return true;
}
class GeneralSolvercase0 : public GeneralSolver
{
    public:
        explicit GeneralSolvercase0(const SolverConfig& config, const TilingData& tiling_data) : GeneralSolver(config) {
            basem_size = tiling_data.get_basem_size();
            basen_size = tiling_data.get_basen_size();
            tilem_size = tiling_data.get_tilem_size();
            tilen_size = tiling_data.get_tilen_size();
            L1 = tiling_data.get_L1();
            CORENUM = tiling_data.get_CORENUM();
            m_size = tiling_data.get_m_size();
            n_size = tiling_data.get_n_size();
        }

        void MapVarVal(uint64_t* vars, TilingData& tiling_data) override;
        double GetObj(uint64_t* vars) override;
        double GetBuffCost(uint64_t* vars) override;
        double GetLeqCost(uint64_t* vars) override;
        bool CheckLocalValid(double* leqs, int32_t idx) override;
        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;
        void GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data);
    private:
        const uint64_t stepm_size_div_align_idx = 0;
        const uint64_t stepn_size_div_align_idx = 1;
        uint64_t k_size{128};
        uint64_t basem_size;
        uint64_t basen_size;
        uint64_t tilem_size;
        uint64_t tilen_size;
        uint64_t L1;
        uint64_t CORENUM;
        uint64_t m_size;
        uint64_t n_size;
};
double GeneralSolvercase0::GetObj(uint64_t vars[])
{
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    return Max((((double)(1)/(double)(32) * Max(128, basen_size) * k_size * stepn_size_div_align) + ((double)(1)/(double)(32) * Max(16, basem_size) * k_size * stepm_size_div_align)), ((double)(1)/(double)(4096) * basem_size * basen_size * k_size));
}
double GeneralSolvercase0::GetBuffCost(uint64_t vars[])
{
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    return ((Min(0, ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1)) * Min(0, ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1))) + (Min(0, ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM)) * Min(0, ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM))));
}
double GeneralSolvercase0::GetLeqCost(uint64_t vars[])
{
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    return ((Max(0, ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1)) * Max(0, ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1))) + (Max(0, ((Max(128, basen_size) * stepn_size_div_align) - tilen_size)) * Max(0, ((Max(128, basen_size) * stepn_size_div_align) - tilen_size))) + (Max(0, ((Max(16, basem_size) * stepm_size_div_align) - tilem_size)) * Max(0, ((Max(16, basem_size) * stepm_size_div_align) - tilem_size))) + (Max(0, ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM)) * Max(0, ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM))));
}
bool GeneralSolvercase0::CheckLocalValid(double leqs[], int32_t idx)
{
    if (idx == 0) {
        return leqs[0] <= 0 && leqs[1] <= 0 && leqs[2] <= 0;
    } else if (idx == 1) {
        return leqs[0] <= 0 && leqs[1] <= 0 && leqs[3] <= 0;
    }
    return true;
}

void GeneralSolvercase0::UpdateLeqs(uint64_t vars[], int32_t idx, double leqs[])
{
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    if (idx == 0) {
        leqs[0] = ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1);
        leqs[1] = ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[2] = ((Max(16, basem_size) * stepm_size_div_align) - tilem_size);
    } else if (idx == 1) {
        leqs[0] = ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1);
        leqs[1] = ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[3] = ((Max(128, basen_size) * stepn_size_div_align) - tilen_size);
    } else if (idx == -1) {
        leqs[0] = ((4 * Max(128, basen_size) * k_size * stepn_size_div_align) + (4 * Max(16, basem_size) * k_size * stepm_size_div_align) - L1);
        leqs[1] = ((tilem_size * tilen_size / (Max(128, basen_size) * Max(16, basem_size) * stepm_size_div_align * stepn_size_div_align)) - CORENUM);
        leqs[2] = ((Max(16, basem_size) * stepm_size_div_align) - tilem_size);
        leqs[3] = ((Max(128, basen_size) * stepn_size_div_align) - tilen_size);
    }
}

void GeneralSolvercase0::MapVarVal(uint64_t* vars, TilingData& tiling_data)
{
    double stepm_size_div_align = static_cast<double>(vars[stepm_size_div_align_idx]);
    double stepn_size_div_align = static_cast<double>(vars[stepn_size_div_align_idx]);
    tiling_data.set_stepn_size((Max(128, basen_size) * stepn_size_div_align));
    tiling_data.set_stepm_size((Max(16, basem_size) * stepm_size_div_align));
}

void GeneralSolvercase0::GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data)
{
    if (solution_num > 0) {
        MapVarVal(solution, tiling_data);
    }
}

bool Gencase0GeneralSolver(TilingData& tiling_data)
{
    uint64_t top_num = 5;
    uint64_t search_length = 1;
    uint64_t iterations = 3;
    bool get_log = false;
    bool simple_ver = false;
    double momentum_factor = 0.9;
    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};

    uint64_t basem_size = tiling_data.get_basem_size();
    uint64_t basen_size = tiling_data.get_basen_size();
    uint64_t tilem_size = tiling_data.get_tilem_size();
    uint64_t tilen_size = tiling_data.get_tilen_size();
    uint64_t L1 = tiling_data.get_L1();
    uint64_t CORENUM = tiling_data.get_CORENUM();
    uint64_t m_size = tiling_data.get_m_size();
    uint64_t n_size = tiling_data.get_n_size();
    int32_t num_var = 2;
    int32_t num_leq = 4;
    uint64_t init_vars[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};
    uint64_t upper_bound[num_var] = {static_cast<uint64_t>((m_size / (Max(16, basem_size)))), static_cast<uint64_t>((n_size / (Max(128, basen_size))))};
    uint64_t lower_bound[num_var] = {static_cast<uint64_t>(1), static_cast<uint64_t>(1)};
    bool update_last[num_var] = {true, true};
    int32_t solution_num = 0;
    uint64_t* solution = new uint64_t[num_var * top_num];
    SolverInput input = {num_var, num_leq, upper_bound, lower_bound, init_vars, update_last};

    GeneralSolvercase0* solver = new GeneralSolvercase0(cfg, tiling_data);
    if (solver != nullptr) {
        if (solver -> Init(input)) {
            if (solver -> Run(solution_num, solution)) {
                solver -> GetResult(solution_num, solution, tiling_data);
                delete solver;
                delete[] solution;
                return true;
            }
        }
    }
    delete solver;
    delete[] solution;
    return false;
}


class TilingCase0Impl : public TilingCaseImpl {
 public:
#ifdef OPEN_TILING_CTX
  Status DoTiling(TilingData &tiling_data, gert::TilingContext *context) override {
#else
  Status DoTiling(TilingData &tiling_data) override {
#endif
    Gencase0L0Solver(tiling_data);
    Gencase0L2Solver(tiling_data);
    Gencase0GeneralSolver(tiling_data);

#ifdef OPEN_TILING_CTX
#endif
    return SUCCESS;
  }
};
#ifdef OPEN_TILING_CTX
Status TilingVarsValidCheck1(TilingData &tiling_data, gert::TilingContext *context)
#else
Status TilingVarsValidCheck1(TilingData &tiling_data)
#endif
{
#ifdef OPEN_TILING_CTX
  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    ATT_LOG("platformInfoPtr is nullptr!");
    return FAILED;
  }
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  auto aivNum = ascendcPlatform.GetCoreNumAiv();
  auto aicNum = ascendcPlatform.GetCoreNumAic();
  auto ubSize;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  auto l1Size;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
  auto l0cSize;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
  auto attrs = context->GetAttrs();
#endif
  return SUCCESS;
}
#ifdef OPEN_TILING_CTX
Status TilingVarsValidCheck0(TilingData &tiling_data, gert::TilingContext *context)
#else
Status TilingVarsValidCheck0(TilingData &tiling_data)
#endif
{
#ifdef OPEN_TILING_CTX
  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    ATT_LOG("platformInfoPtr is nullptr!");
    return FAILED;
  }
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  auto aivNum = ascendcPlatform.GetCoreNumAiv();
  auto aicNum = ascendcPlatform.GetCoreNumAic();
  auto ubSize;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  auto l1Size;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
  auto l0cSize;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
  auto attrs = context->GetAttrs();
  auto _ptr = attrs->GetAttrPointer<>(0U);
  if (_ptr == nullptr) {
    ATT_LOG("_ptr is nullptr!");
    return FAILED;
  }
    = *_ptr;
  if (( < ) || ( > )) {
    ATT_LOG("( < ) || ( > ), invalid optional att!");
    return FAILED;
  }
#endif
  if ((tiling_data.m_size < 1) || (tiling_data.m_size > 10000)) {
    ATT_LOG("(tiling_data.m_size < 1) || (tiling_data.m_size > 10000), invalid input var!");
    return FAILED;
  }
  return SUCCESS;
}

#ifdef OPEN_TILING_CTX
Status GetTiling(TilingData &tiling_data, gert::TilingContext *context, uint32_t tilingCaseId) {
#else
Status GetTiling(TilingData &tiling_data, uint32_t tilingCaseId) {
#endif
  TilingCaseImplPtr tilingCaseImplPtr;
  switch(tilingCaseId) {
    case 1u:
#ifdef OPEN_TILING_CTX
      if (TilingVarsValidCheck1(tiling_data, context) != SUCCESS) {
#else
      if (TilingVarsValidCheck1(tiling_data) != SUCCESS) {
#endif
        return FAILED;
      }
      tilingCaseImplPtr = std::make_shared<TilingCase1Impl>();
      break;
    case 0u:
#ifdef OPEN_TILING_CTX
      if (TilingVarsValidCheck0(tiling_data, context) != SUCCESS) {
#else
      if (TilingVarsValidCheck0(tiling_data) != SUCCESS) {
#endif
        return FAILED;
      }
      tilingCaseImplPtr = std::make_shared<TilingCase0Impl>();
      break;
    default:
      return FAILED;
  }
  if (tilingCaseImplPtr == nullptr) {
    return FAILED;
  }
#ifdef OPEN_TILING_CTX
  const auto ret = tilingCaseImplPtr->DoTiling(tiling_data, context);
#else
  const auto ret = tilingCaseImplPtr->DoTiling(tiling_data);
#endif
  if (ret != SUCCESS) {
    return ret;
  }
  return SUCCESS;
}
} // namespace att
