#include <cstdlib>
#include <iostream>
#include <memory.h>
#ifdef GTEST
#define private public
#define protected public
#endif
#ifdef DEBUG
#define L0_LOG(log)                                                            \
  do {                                                                         \
    std::cout << "[L0 SOLVER ERROR]" << log << std::endl;                      \
  } while (0)
#else
#define L0_LOG(log)
#endif

static uint32_t candidate_size = 7;
static uint32_t candidate_value[] = {16, 32, 64, 128, 256, 512, 1024};
static double CORE_NUM_RATIO = 0.6;
static uint32_t UPPER_BOUND_RATIO = 2;
struct L0Var {
  uint32_t max_value{0};
  bool bind_multicore{false};
  uint32_t align{0};
  uint32_t prompt_align{0};
  uint32_t idx;
  uint32_t value{0};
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
  explicit L0TileSolver(L0TileInput &input) : input_(input) {}
  L0TileSolver() {}
  ~L0TileSolver() {
    delete[] sortedvars_;
    delete[] output_;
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
  uint32_t GetBestAlign(uint32_t &i);
  void IterativeRun(uint32_t &loop_num, uint32_t *best_var_value);
  int32_t MaxCoreNum(const L0Var *l0_vars, uint32_t &core_num);
  uint32_t GetMacUse() const;
  L0Var *sortedvars_{nullptr};
  int32_t max_corenum_{-1};
  int32_t max_macuse_{-1};
};

uint32_t L0TileSolver::GetBestAlign(uint32_t &i) {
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

int32_t L0TileSolver::MaxCoreNum(const L0Var *l0_vars, uint32_t core_num) {
  uint32_t total_block_size = 1u;
  for (uint32_t i = 0; i < input_.size; i++) {
    auto var = l0_vars[i];
    uint32_t block_num =
        var.bind_multicore
            ? (var.max_value + std::max(var.value, var.prompt_align) - 1) /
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

void L0TileSolver::IterativeRun(uint32_t &loop_num, uint32_t *best_var_value) {
  for (uint32_t i = 0; i < candidate_size; i++) {
    uint32_t candi_value = candidate_value[i];
    auto &l0_tile = sortedvars_[loop_num];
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
    if (loop_num == input_.size - 1) {
      if (!CheckBufferUseValid()) {
        break;
      }
      int32_t usage = GetMacUse();
      int32_t core_num = MaxCoreNum(input_.l0_vars, input_.core_num);
      if ((core_num >= max_corenum_ ||
           core_num >= input_.core_num * CORE_NUM_RATIO) &&
          usage >= max_macuse_) {
        max_corenum_ = core_num;
        max_macuse_ = usage;
        for (uint32_t k = 0; k < input_.size; k++) {
          best_var_value[k] = input_.l0_vars[k].value;
        }
      }
    } else {
      IterativeRun(loop_num + 1, best_var_value);
    }
  }
}

void L0TileSolver::UpdateAlign() {
  for (uint32_t i = 0; i < input_.size; i++) {
    uint32_t best_align = GetBestAlign(i);
    input_.l0_vars[i].prompt_align = best_align;
  }
}

bool L0TileSolver::CheckInput() {
  if (input_.l0_vars == nullptr) {
    L0_LOG("Input basevar is null");
    return false;
  }
  if (input_.size == 0) {
    L0_LOG("Size is 0, no l0 arg to be solved");
    return false;
  }
  if (input_.size > 3) {
    L0_LOG("L0 solver does not support more than 3 input args");
    return false;
  }
  if (input_.core_num == 0) {
    L0_LOG("Corenum is 0");
    return false;
  }
  for (uint32_t i = 0; i < input_.size; i++) {
    auto var = input_.l0_vars[i];
    if (var.max_value == 0 || var.align == 0 || var.prompt_align == 0) {
      L0_LOG("Input [" + std::to_string(i) + "] exists 0");
      return false;
    }
    if (var.align > var.prompt_align) {
      L0_LOG("Input [" + std::to_string(i) +
             "] align is larger than prompt align");
      return false;
    }
  }
  return true;
}

void L0TileSolver::InitInput() {
  for (uint32_t i = 0; i < input_.size; i++) {
    auto &var = input_.l0_vars[i];
    var.max_value = (var.max_value + var.align - 1) / var.align * var.align;
    var.idx = i;
  }
}

bool L0TileSolver::CheckOutput() {
  if (output_ == nullptr) {
    L0_LOG("Output is null");
    return false;
  }
  for (uint32_t i = 0; i < input_.size; i++) {
    if (output_[i] == 0u) {
      L0_LOG("Output [" + std::to_string(i) + "] is 0");
      return false;
    }
  }
  return true;
}

bool L0TileSolver::Run() {
  if (!CheckInput()) {
    L0_LOG("Check input failed");
    return false;
  }
  InitInput();
  UpdateAlign();
  sortedvars_ = new L0Var[input_.size];
  output_ = new uint32_t[input_.size]();
  std::copy(input_.l0_vars, input_.l0_vars + input_.size, sortedvars_);
  std::sort(sortedvars_, sortedvars_ + input_.size, L0VarCmp);
  IterativeRun(0, output_);
  if (!CheckOutput()) {
    L0_LOG("Check output failed");
    return false;
  }
  return true;
}