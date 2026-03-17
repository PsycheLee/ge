# 场景 C（不同切分方案）共享对象优化方案设计

**日期**: 2026-03-17
**场景**: 图结构相同，但切分方案不同，导致性能模型代码完全不同

---

## 一、场景 C 定义

### 1.1 场景描述

**图结构相同**：使用相同的数据流（Load → Store）
**切分方案不同**：每个 TilingCase 使用不同的 TileSplit/BlockSplit 组合

| TilingCase | 切分方案 | 预期性能模型差异 |
|-----------|---------|----------------|
| Tc0 | `TileSplit → BlockSplit` | 标准两级切分公式 |
| Tc1 | `BlockSplit → TileSplit` | 反向切分公式（参数顺序不同） |
| Tc2 | `BlockSplit → BlockSplit` | 两级Block切分公式 |
| Tc3 | `TileSplit → TileSplit` | 两级Tile切分公式 |
| Tc4 | `Tile → Block → Tile` | 三层切分公式 |

### 1.2 代码生成结果

**每个 TilingCase 生成**：
- 不同的 `GetPerfStatic()` 函数
- 不同的 `GetUbSizeStatic()` 函数
- 不同的 `SatisfyThresholdUBSize()` 函数

**原因**：切分方案决定了性能模型的计算逻辑

---

## 二、代码重复分析

### 2.1 可共享部分（约 20-30%）

```cpp
// ========== 完全相同，可共享 ==========

// 1. 数据结构定义（~500 行）
class TilingCaseImpl {
  virtual ~TilingCaseImpl() = default;
  virtual bool GetTiling(TilingData &tiling_data, double &cur_ub_ratio) = 0;
  virtual double GetPerf(TilingData &tiling_data) = 0;
  virtual void TilingSummary(TilingData &tiling_data, double &cur_ub_ratio) = 0;
};

// 2. 工具函数（~200 行）
inline double TernaryOp(bool cond, double true_val, double false_val) {
  return cond ? true_val : false_val;
}

inline bool IsEqual(double a, double b) {
  return std::abs(a - b) < 1e-6;
}

inline double Mod(double dividend, double divisor) {
  return dividend - divisor * std::floor(dividend / divisor);
}

// 3. TilingCase 工厂框架（~300 行）
class TilingCase0 : public TilingCaseImpl {
  bool GetTiling(TilingData &tiling_data, double &cur_ub_ratio) override {
    // 框架代码相同
    if (!DoTiling(tiling_data)) return false;
    TilingSummary(tiling_data, cur_ub_ratio);
    return true;
  }
};

// 4. GetTiling 入口函数（~100 行）
bool GetTiling(TilingData &tiling_data, ...) {
  auto tiling_case = CreateTilingCase(tiling_case_id);
  return tiling_case->GetTiling(tiling_data, cur_ub_ratio);
}
```

### 2.2 不可共享部分（约 70-80%）

```cpp
// ========== 完全不同，无法共享 ==========

// 1. GetPerfStatic() - 每个切分方案逻辑不同（~500 行 × 5 = 2500 行）
double GetPerfStatic_Tc0(...) {
  // TileSplit → BlockSplit 的特定逻辑
  bool load1_cond = (4 * t_size) < 25000;
  double perf = CalculateTwoLevelTilePerf(...);
}

double GetPerfStatic_Tc1(...) {
  // BlockSplit → TileSplit 的特定逻辑（参数顺序完全不同）
  bool load1_cond = (4 * tb_size) < 50000;  // 不同的阈值
  double perf = CalculateReverseSplitPerf(...);
}

double GetPerfStatic_Tc2(...) {
  // BlockSplit → BlockSplit 的特定逻辑
  // ...
}

// 2. GetUbSizeStatic() - 每个切分方案逻辑不同（~50 行 × 5 = 250 行）
int64_t GetUbSizeStatic_Tc0(...) {
  // TileSplit → BlockSplit 的 UB 计算
}

int64_t GetUbSizeStatic_Tc1(...) {
  // BlockSplit → TileSplit 的 UB 计算（可能使用不同的轴）
}

// 3. Solver 类的成员变量（~100 行 × 5 = 500 行）
class Solver_Tc0 {
  double Tb_size;  // Block 后的 size
  double t_size;   // Tile 后的 size
};

class Solver_Tc1 {
  double B_size;   // Block 的 size
  double bt_size;  // Block 后 Tile 的 size
};
```

---

## 三、共享对象文件方案设计

### 3.1 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│  solver_common.so (共享库)                                  │
├─────────────────────────────────────────────────────────────┤
│  可共享部分（~1,100 行）                                    │
│  ├── 工具函数：TernaryOp, IsEqual, Mod 等                  │
│  ├── TilingCaseImpl 基类                                    │
│  ├── TilingCase 工厂框架                                    │
│  └── GetTiling 入口框架                                     │
└─────────────────────────────────────────────────────────────┘
                            ↑ 引用
┌─────────────────────────────────────────────────────────────┐
│  tc0_tiling_func.cpp  (~2,500 行，仍需大量特定代码)          │
├─────────────────────────────────────────────────────────────┤
│  #include "solver_common.h"                                 │
│                                                             │
│  // Tc0 特定的性能模型（无法共享）                           │
│  double GetPerfStatic_Tc0(...) { /* 500 行特定逻辑 */ }     │
│  int64_t GetUbSizeStatic_Tc0(...) { /* 50 行特定逻辑 */ }   │
│                                                             │
│  // Tc0 特定的 Solver 实现                                   │
│  class Solver_Tc0 : public SolverBase { ... };              │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  tc1_tiling_func.cpp  (~2,500 行，仍需大量特定代码)          │
├─────────────────────────────────────────────────────────────┤
│  #include "solver_common.h"                                 │
│                                                             │
│  // Tc1 特定的性能模型（与 Tc0 完全不同）                     │
│  double GetPerfStatic_Tc1(...) { /* 500 行特定逻辑 */ }     │
│  int64_t GetUbSizeStatic_Tc1(...) { /* 50 行特定逻辑 */ }   │
│                                                             │
│  // Tc1 特定的 Solver 实现                                   │
│  class Solver_Tc1 : public SolverBase { ... };              │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 实现细节

#### Step 1：创建公共头文件

```cpp
// solver_common.h
#ifndef SOLVER_COMMON_H
#define SOLVER_COMMON_H

#include <vector>
#include <map>
#include <algorithm>

// ========== 工具函数（完全可共享）==========
inline double TernaryOp(bool cond, double true_val, double false_val) {
  return cond ? true_val : false_val;
}

inline bool IsEqual(double a, double b) {
  return std::abs(a - b) < 1e-6;
}

inline double Mod(double dividend, double divisor) {
  return dividend - divisor * std::floor(dividend / divisor);
}

inline int64_t Ceiling(double value) {
  return static_cast<int64_t>(std::ceil(value));
}

// ========== TilingCaseImpl 基类（框架可共享）==========
template<typename TilingDataType>
class TilingCaseImpl {
public:
  virtual ~TilingCaseImpl() = default;
  virtual bool GetTiling(TilingDataType &tiling_data, double &cur_ub_ratio) = 0;
  virtual double GetPerf(TilingDataType &tiling_data) = 0;
  virtual void TilingSummary(TilingDataType &tiling_data, double &cur_ub_ratio) = 0;
};

// ========== Solver 基类（接口可共享，实现需特定）==========
template<typename TilingDataType>
class SolverBase {
public:
  virtual ~SolverBase() = default;
  virtual double GetPerf() = 0;
  virtual int64_t GetUbSize() = 0;
};

#endif
```

#### Step 2：每个 TilingCase 的特定代码

```cpp
// tc0_tiling_func.cpp
#include "solver_common.h"

// ========== Tc0 特定的性能模型 ==========
double GetPerfStatic_Tc0(const PipeType &pipe_type, double symbol,
                         double block_dim, double Tb_size, double t_size) {
  // TileSplit → BlockSplit 的特定计算逻辑
  bool load1_cond = (4 * t_size) < 25000;
  double load1_case = ((4 * t_size / (((7.30 / block_dim) + 7.90))) + 27.01);
  double load1_node = TernaryOp(load1_cond, load1_case, load1_case);
  // ... 约 500 行特定逻辑
  return final_perf;
}

int64_t GetUbSizeStatic_Tc0(double t_size) {
  // TileSplit → BlockSplit 的 UB 计算
  auto temp0 = (4 * t_size);
  auto temp1 = Rational(1, 32);
  auto temp2 = (temp1 * temp0);
  auto temp3 = Ceiling(temp2);
  // ... 约 50 行特定逻辑
  return calculated_ub;
}

// ========== Tc0 特定的 Solver 实现 ==========
class Solver_Tc0 : public SolverBase<AscGraph0ScheduleResult0G0TilingData> {
public:
  double GetPerf() override {
    double symbol = static_cast<double>(input_.input_vars[0]->value);
    double block_dim = 1;
    double Tb_size = static_cast<double>(input_.pure_mc_vars[0]->value);
    double t_size = static_cast<double>(input_.local_buffer_vars[0]->value);
    return GetPerfStatic_Tc0(PipeType::ALL, symbol, block_dim, Tb_size, t_size);
  }

  int64_t GetUbSize() override {
    double t_size = static_cast<double>(input_.local_buffer_vars[0]->value);
    return GetUbSizeStatic_Tc0(t_size);
  }
};
```

---

## 四、收益分析（场景 C）

### 4.1 代码量收益

| 代码部分 | 原来行数 | 现在行数 | 减少行数 | 减少比例 |
|---------|---------|---------|---------|---------|
| 工具函数 | 200 | 200 (共享) | 0 | 0% |
| TilingCaseImpl 框架 | 500 | 500 (共享) | 0 | 0% |
| GetPerfStatic × 5 | 2,500 | 2,500 | 0 | **0%** |
| GetUbSizeStatic × 5 | 250 | 250 | 0 | **0%** |
| Solver 实现 × 5 | 500 | 500 | 0 | **0%** |
| TilingCase 工厂 × 5 | 1,000 | 1,000 | 0 | **0%** |
| **总计** | **4,950** | **4,950** | **0** | **0%** |

**结论**：在场景 C 下，**代码量减少为 0%**，因为核心计算逻辑完全不同。

### 4.2 编译时间收益

```
原来：
  ATT 生成：5 个文件 × 990 行 = 4,950 行 → ~4,000 ms
  编译：5 个文件 × 500 ms = 2,500 ms
  总计：6,500 ms

现在（使用共享库）：
  公共库编译：~200 ms
  5 个文件编译：5 × 500 ms = 2,500 ms（每个文件仍然包含大量特定代码）
  链接：~100 ms
  总计：2,800 ms

减少：6,500 - 2,800 = 3,700 ms (56.9%)
```

**注意**：编译时间的减少主要是因为公共库只编译一次，但由于每个文件仍包含大量特定代码，实际收益有限。

### 4.3 实际收益评估（保守）

考虑到实际情况：

| 指标 | 原来值 | 现在值 | 减少比例 |
|------|--------|--------|---------|
| **代码量** | 4,950 行 | 4,950 行 | **0%** |
| **编译时间** | 6,500 ms | ~5,500 ms | **15-20%** |
| **维护成本** | 中 | 高（引入依赖） | - |

---

## 五、方案评估

### 5.1 优势

1. ✅ 提取了公共框架代码（约 20-30%）
2. ✅ 减少了编译时间（约 15-20%）
3. ✅ 提供了标准化的接口

### 5.2 劣势

1. ❌ **代码量几乎没有减少**（0%）
2. ❌ 增加了复杂度（引入共享库依赖）
3. ❌ 每个文件仍需大量特定代码
4. ❌ 维护成本增加
5. ❌ 调试更困难

### 5.3 与其他方案对比

| 方案 | 代码减少 | 编译时间减少 | 维护成本 | 推荐度 |
|------|---------|-------------|---------|--------|
| **共享对象文件** | 0% | 15-20% | 高 | ⭐⭐ |
| D2 P2 宏 | 0% | 0-5% | 中 | ⭐ |
| PCH 优化 | 0% | 30-40% | 低 | ⭐⭐⭐ |
| Unity Build | 0% | 10-15% | 低 | ⭐⭐ |

---

## 六、最终建议

### 6.1 不推荐在场景 C 下实施共享对象文件方案

**理由**：

1. **收益极低**：代码量减少 0%，编译时间只减少 15-20%
2. **成本过高**：2-3 周开发时间，引入复杂依赖
3. **性价比差**：投入远大于产出

### 6.2 推荐方案

**场景 C 下推荐使用 PCH 优化**：

| 方案 | 实施时间 | 收益 | 风险 |
|------|---------|------|------|
| **PCH 优化** | 2-3 天 | 30-40% 编译时间减少 | 低 |
| Unity Build | 1 天 | 10-15% 编译时间减少 | 低 |
| ccache + distcc | 1 周 | 开发阶段 50-75% | 低 |

**组合方案**：PCH + Unity Build + ccache

- 实施时间：1 周
- 编译时间减少：40-50%（首次），80-90%（增量编译）
- 代码量减少：0%
- 风险：低

---

## 七、总结

### 7.1 关键结论

**场景 C（不同切分方案）下**：
- 共享对象文件方案**不适用**
- 核心问题是**性能模型逻辑完全不同**，无法共享
- 只能共享框架代码（20-30%），但收益不足以抵消成本

### 7.2 决策矩阵

| 场景 | 代码相似度 | 共享对象方案推荐度 | 推荐替代方案 |
|------|-----------|-----------------|-------------|
| **场景 A（相同结构）** | 100% | ⭐⭐⭐⭐⭐ | 共享对象文件 |
| **场景 B（相似结构）** | 80% | ⭐⭐⭐⭐ | 共享对象文件 + Traits |
| **场景 C（不同切分）** | 20-30% | ⭐⭐ | PCH + Unity Build |

### 7.3 实施建议

**对于 G5_TC5_R2 场景**：
- 如果确认是场景 A（相同切分方案）→ 使用共享对象文件方案
- 如果是场景 C（不同切分方案）→ 使用 PCH + Unity Build 方案

---

**文档完成日期**: 2026-03-17
**作者**: Claude Code
