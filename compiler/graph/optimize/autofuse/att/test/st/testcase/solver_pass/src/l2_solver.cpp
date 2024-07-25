#include <iostream>
#ifdef GTEST
#define private public
#define protected public
#endif
#ifdef DEBUG
#define L2_LOG(log)                                                            \
  do {                                                                         \
    std::cout << "[L2 SOLVER ERROR]" << log << std::endl;                      \
  } while (0)
#else
#define L2_LOG(log)
#endif

uint32_t CeilDivision(uint32_t &a, uint32_t &b) {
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
  explicit L2TileSolver(L2TileInput &input) : input_(input) {};
  L2TileSolver() {}
  ~L2TileSolver() {
    delete[] blocknum_per_tile_;
    delete[] size_per_tile_;
    delete[] tilenum_;
    delete[] total_blocknum_;
  }
  bool Run();
  uint32_t *GetL2Tile() { return size_per_tile_; }

protected:
  virtual uint32_t GetL2Use() = 0;
  virtual bool IsClash(uint32_t &idx) = 0;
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
    L2_LOG("Input l2var is null");
    return false;
  }
  if (input_.size == 0 || input_.core_num == 0 || input_.l2_size == 0) {
    L2_LOG("Exist input 0, please check size, core_num and l2_size");
    return false;
  }
  for (uint32_t i = 0; i < input_.size; i++) {
    auto var = input_.l2_vars[i];
    if (var.align == 0 || var.base_val == 0 || var.max_value == 0) {
      L2_LOG("Input [" + std::to_string(i) + "] exists 0");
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
    L2_LOG("No solution, l2 size is too small");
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
    L2_LOG("Check input failed");
    return false;
  }
  if (!CheckSolvable()) {
    L2_LOG("Check Solvable failed");
    return false;
  }
  InitInput();
  uint32_t core_num = input_.core_num;
  uint32_t l2_size = input_.l2_size;
  blocknum_per_tile_ = new uint32_t[input_.size];
  size_per_tile_ = new uint32_t[input_.size];
  tilenum_ = new uint32_t[input_.size];
  total_blocknum_ = new uint32_t[input_.size];

  while (GetL2Use() > l2_size) {
    for (uint32_t i = 0; i < input_.size; i++) {
      auto &var = input_.l2_vars[i];
      var.value = var.align < var.value ? var.value - var.align : var.align;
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
      if (blocknum_per_tile_[i] == 1) {
        break;
      }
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