# 性能公式子项分解与可读性提升 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 提升性能公式在日志输出和生成代码中的可读性，通过语义子项分解让开发者能快速理解公式含义。

**Architecture:** 扩展 `PerfOutputInfo` 结构体添加 `sub_items` Map 存储，改造核心 API 函数（LoadStoreFunc、SimpleLinear 等）填充子项，在日志和代码生成处使用子项生成格式化输出。

**Tech Stack:** C++17, GE Symbolic Expression, nlohmann/json

---

## 文件结构

| 文件 | 职责 |
|-----|------|
| `api_perf.h` | `PerfOutputInfo` 结构体定义，添加 `sub_items`、格式化方法声明 |
| `api_perf_utils.h/cpp` | `AddSubItem`、`ToCompactString`、`ToExpandedString` 实现，核心 API 改造 |
| `pipe_perf_expr.cpp` | 日志输出集成，使用紧凑型格式 |
| `tiling_code_gen_impl.cpp` | 代码注释集成，使用展开型格式 |
| `test_perf_sub_items.cpp` | 新增单元测试文件 |

---

## Task 1: 扩展 PerfOutputInfo 结构体

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/api_perf.h`

- [ ] **Step 1: 在 PerfOutputInfo 中添加 sub_items 成员和方法声明**

在 `api_perf.h` 的 `PerfOutputInfo` 结构体中添加：

```cpp
struct PerfOutputInfo {
  std::map<PipeType, Expr> pipe_res;
  TernaryOpMap ternary_ops;
  std::map<std::string, Expr> sub_items;  // 新增：子项存储
  vector<CacheLineConfig> *cache_line_config{nullptr};

  // 新增：添加子项（自动过滤零值）
  void AddSubItem(const std::string &name, const Expr &expr);

  // 新增：格式化输出方法
  std::string ToCompactString();   // 紧凑型，用于日志
  std::string ToExpandedString(const std::string &prefix);  // 展开型，用于代码注释

  std::string ToString() {
    std::string res;
    auto replace_vars = ConcursiveReplaceVars(ternary_ops);
    for (const auto &pair : pipe_res) {
      res += PipeType2Str.at(pair.first) + ":" + Str(pair.second.Replace(replace_vars)) + ",";
    }
    return res;
  }
};
```

- [ ] **Step 2: 验证头文件编译通过**

Run: `cd /home/zhangshengjie/code/GE3/ge && g++ -std=c++17 -c compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/api_perf.h -I. -I inc 2>&1 | head -20`

Expected: 可能有其他文件的编译错误，但 api_perf.h 的改动应无语法错误

- [ ] **Step 3: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/api_perf.h
git commit -m "feat(att): 扩展 PerfOutputInfo 添加 sub_items 和格式化方法声明

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 2: 实现 AddSubItem 方法

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.h`

- [ ] **Step 1: 在 api_perf_utils.h 中添加函数声明**

```cpp
// 在 namespace att 中添加
// 子项辅助函数
void AddSubItemToPerfInfo(PerfOutputInfo &perf_info, const std::string &name, const Expr &expr);
```

- [ ] **Step 2: 在 api_perf_utils.cpp 中实现 AddSubItem**

在文件末尾添加实现：

```cpp
void AddSubItemToPerfInfo(PerfOutputInfo &perf_info, const std::string &name, const Expr &expr) {
  // 静态常量且值为 0 时不添加
  if (expr.IsConstExpr()) {
    int32_t val = 0;
    if (expr.GetConstValue(val) && val == 0) {
      GELOGD("Skip sub_item [%s] with zero value", name.c_str());
      return;
    }
  }
  perf_info.sub_items[name] = expr;
  GELOGD("Add sub_item [%s] = %s", name.c_str(), Str(expr).c_str());
}
```

- [ ] **Step 3: 编写单元测试**

创建测试文件 `tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items.cpp`：

```cpp
#include <iostream>
#include "gtest/gtest.h"
#include "api_perf_register/api_perf.h"
#include "api_perf_register/utils/api_perf_utils.h"

using namespace att;

class UTestPerfSubItems : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(UTestPerfSubItems, test_add_sub_item_normal) {
  PerfOutputInfo perf_info;
  Expr val = CreateExpr(100);
  AddSubItemToPerfInfo(perf_info, "base_cost", val);
  EXPECT_EQ(perf_info.sub_items.size(), 1U);
  EXPECT_EQ(perf_info.sub_items.count("base_cost"), 1U);
}

TEST_F(UTestPerfSubItems, test_add_sub_item_zero_filtered) {
  PerfOutputInfo perf_info;
  Expr zero_val = CreateExpr(0);
  AddSubItemToPerfInfo(perf_info, "penalty", zero_val);
  EXPECT_EQ(perf_info.sub_items.size(), 0U);
}

TEST_F(UTestPerfSubItems, test_add_sub_item_non_const_not_filtered) {
  PerfOutputInfo perf_info;
  Expr dynamic_val = CreateExpr("dynamic_var");
  AddSubItemToPerfInfo(perf_info, "dynamic_cost", dynamic_val);
  EXPECT_EQ(perf_info.sub_items.size(), 1U);
}

TEST_F(UTestPerfSubItems, test_add_multiple_sub_items) {
  PerfOutputInfo perf_info;
  AddSubItemToPerfInfo(perf_info, "base_cycles", CreateExpr(172));
  AddSubItemToPerfInfo(perf_info, "head_cost", CreateExpr(27));
  AddSubItemToPerfInfo(perf_info, "penalty", CreateExpr(0));  // 应被过滤
  EXPECT_EQ(perf_info.sub_items.size(), 2U);
}
```

- [ ] **Step 4: 运行单元测试验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target test_perf_sub_items 2>&1 | tail -20`

Expected: 编译成功

Run: `cd /home/zhangshengjie/code/GE3/ge/build && ./tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items`

Expected: 4 tests passed

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.h
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp
git add tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items.cpp
git commit -m "feat(att): 实现 AddSubItem 方法并添加单元测试

- 实现零值自动过滤逻辑
- 添加 4 个单元测试用例

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 3: 实现格式化输出方法

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.h`

- [ ] **Step 1: 在 api_perf_utils.h 中添加函数声明**

```cpp
// 格式化输出函数
std::string PerfInfoToCompactString(const PerfOutputInfo &perf_info);
std::string PerfInfoToExpandedString(const PerfOutputInfo &perf_info, const std::string &prefix);
```

- [ ] **Step 2: 实现 ToCompactString（紧凑型）**

在 `api_perf_utils.cpp` 中添加：

```cpp
std::string PerfInfoToCompactString(const PerfOutputInfo &perf_info) {
  std::string res;
  auto replace_vars = ConcursiveReplaceVars(perf_info.ternary_ops);

  for (const auto &pair : perf_info.pipe_res) {
    auto pipe_iter = PipeType2Str.find(pair.first);
    if (pipe_iter == PipeType2Str.end()) {
      continue;
    }

    res += pipe_iter->second + " = ";

    if (!perf_info.sub_items.empty()) {
      std::vector<std::string> item_strs;
      for (const auto &item : perf_info.sub_items) {
        Expr replaced = item.second.Replace(replace_vars);
        item_strs.push_back(item.first + "=" + Str(replaced));
      }
      res += "(" + JoinStrings(item_strs, " + ") + ")";

      // 添加最终结果
      Expr final_res = pair.second.Replace(replace_vars);
      res += " = " + Str(final_res);
    } else {
      res += Str(pair.second.Replace(replace_vars));
    }
  }
  return res;
}

namespace {
std::string JoinStrings(const std::vector<std::string> &strs, const std::string &delimiter) {
  std::string result;
  for (size_t i = 0; i < strs.size(); ++i) {
    if (i > 0) {
      result += delimiter;
    }
    result += strs[i];
  }
  return result;
}
}
```

- [ ] **Step 3: 实现 ToExpandedString（展开型）**

```cpp
std::string PerfInfoToExpandedString(const PerfOutputInfo &perf_info, const std::string &prefix) {
  std::string res;
  auto replace_vars = ConcursiveReplaceVars(perf_info.ternary_ops);

  for (const auto &pair : perf_info.pipe_res) {
    auto pipe_iter = PipeType2Str.find(pair.first);
    if (pipe_iter == PipeType2Str.end()) {
      continue;
    }

    res += " * " + prefix + "_" + pipe_iter->second + "_perf:\n";

    // 输出子项（带公式和结果）
    for (const auto &item : perf_info.sub_items) {
      Expr replaced = item.second.Replace(replace_vars);
      std::string expr_str = Str(item.second);
      std::string result_str = Str(replaced);

      // 如果表达式和结果相同，只显示一个
      if (expr_str == result_str) {
        res += " *   " + item.first + " = " + result_str + "\n";
      } else {
        res += " *   " + item.first + " = " + expr_str + " = " + result_str + "\n";
      }
    }

    // 输出最终公式
    if (!perf_info.sub_items.empty()) {
      std::string formula;
      for (const auto &item : perf_info.sub_items) {
        if (!formula.empty()) {
          formula += " + ";
        }
        formula += item.first;
      }
      Expr final_res = pair.second.Replace(replace_vars);
      res += " *   perf = " + formula + " = " + Str(final_res) + "\n";
    }
  }
  return res;
}
```

- [ ] **Step 4: 添加 JoinStrings 辅助函数声明**

在 `api_perf_utils.cpp` 的匿名命名空间中添加：

```cpp
namespace {
std::string JoinStrings(const std::vector<std::string> &strs, const std::string &delimiter);
}
```

- [ ] **Step 5: 扩展单元测试**

在 `test_perf_sub_items.cpp` 中添加：

```cpp
TEST_F(UTestPerfSubItems, test_to_compact_string) {
  PerfOutputInfo perf_info;
  perf_info.sub_items["base_cycles"] = CreateExpr(172);
  perf_info.sub_items["head_cost"] = CreateExpr(27);
  perf_info.pipe_res[PipeType::AIV_MTE2] = CreateExpr(199);

  std::string compact = PerfInfoToCompactString(perf_info);
  EXPECT_TRUE(compact.find("AIV_MTE2") != std::string::npos);
  EXPECT_TRUE(compact.find("base_cycles=172") != std::string::npos);
  EXPECT_TRUE(compact.find("head_cost=27") != std::string::npos);
  std::cout << "Compact: " << compact << std::endl;
}

TEST_F(UTestPerfSubItems, test_to_expanded_string) {
  PerfOutputInfo perf_info;
  perf_info.sub_items["base_cycles"] = CreateExpr(172);
  perf_info.sub_items["head_cost"] = CreateExpr(27);
  perf_info.pipe_res[PipeType::AIV_MTE2] = CreateExpr(199);

  std::string expanded = PerfInfoToExpandedString(perf_info, "Load_0");
  EXPECT_TRUE(expanded.find("Load_0_AIV_MTE2_perf") != std::string::npos);
  EXPECT_TRUE(expanded.find("base_cycles = 172") != std::string::npos);
  EXPECT_TRUE(expanded.find("perf = base_cycles + head_cost") != std::string::npos);
  std::cout << "Expanded:\n" << expanded << std::endl;
}
```

- [ ] **Step 6: 运行单元测试验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target test_perf_sub_items && ./tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items`

Expected: 6 tests passed

- [ ] **Step 7: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.h
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp
git add tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items.cpp
git commit -m "feat(att): 实现 ToCompactString 和 ToExpandedString 格式化方法

- 紧凑型：base_cycles=172 + head_cost=27 = 199
- 展开型：多行显示，带公式和结果
- 添加 2 个单元测试

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 4: 改造 LoadStoreFunc 添加子项

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`

- [ ] **Step 1: 定位 LoadStoreFunc 函数**

找到 `LoadStoreFunc` 函数（约在第 289-323 行）

- [ ] **Step 2: 改造 LoadStoreFunc 填充子项**

修改函数，在计算过程中调用 `AddSubItemToPerfInfo`：

```cpp
ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                         const Expr &stride, Expr &res, bool expand_data, PerfOutputInfo &perf_res) {
  (void)stride;
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  GE_ASSERT_TRUE(param_map.find("h") != param_map.end(), "Param h not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("a") != param_map.end(), "Param a not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("b") != param_map.end(), "Param b not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("hl") != param_map.end(), "Param hl not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("data_type_size") != param_map.end(), "Param data_type_size not found in param_map.");

  Expr h = CreateExpr(param_map.at("h"));
  Expr a = CreateExpr(param_map.at("a"));
  Expr b = CreateExpr(param_map.at("b"));
  Expr hl = CreateExpr(param_map.at("hl"));
  Expr data_type_size = CreateExpr(static_cast<int32_t>(param_map.at("data_type_size")));
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });

  // 子项1: data_size
  Expr data_size = ge::sym::Mul(dim_product, data_type_size);
  AddSubItemToPerfInfo(perf_res, "data_size", data_size);

  Expr ub_align = CreateExpr(32);
  Expr blockdim = CreateExpr("block_dim");
  Expr t = ge::sym::Add(a, ge::sym::Div(b, blockdim));

  // 子项2: throughput
  AddSubItemToPerfInfo(perf_res, "throughput", t);

  Expr actual_data_size = data_size;
  if (expand_data) {
    Expr blocklen = ge::sym::Mul(dims[dims.size() - 1UL], data_type_size);
    actual_data_size = ge::sym::Mul(ge::sym::Div(data_size, blocklen), kMte2UbStrideAlignSize);
  }

  auto cycles = ge::sym::Div(actual_data_size, t);

  // 子项3: base_cycles
  AddSubItemToPerfInfo(perf_res, "base_cycles", cycles);

  // 子项4: head_cost
  AddSubItemToPerfInfo(perf_res, "head_cost", h);

  // 32B非对齐的惩罚项，hl=1时需要加该惩罚项
  // penalty = (512 / 2 - (h + 512 / t)) * hl
  Expr penalty = hl * (CreateExpr(256) - (h + ge::sym::Div(CreateExpr(512), t)));

  // 子项5: align_penalty
  AddSubItemToPerfInfo(perf_res, "align_penalty", penalty);

  res = ge::sym::Add(ge::sym::Add(cycles, h), penalty);
  return ge::SUCCESS;
}
```

- [ ] **Step 3: 修改 LoadStoreFunc 重载版本**

找到不带 `PerfOutputInfo` 参数的重载版本，添加转发：

```cpp
ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                         const Expr &stride, Expr &res, bool expand_data) {
  PerfOutputInfo dummy_perf;
  return LoadStoreFunc(param_map, dims, stride, res, expand_data, dummy_perf);
}
```

- [ ] **Step 4: 编译验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target att_api_perf_utils 2>&1 | tail -30`

Expected: 编译成功

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp
git commit -m "feat(att): 改造 LoadStoreFunc 添加子项填充

- 添加 data_size, throughput, base_cycles, head_cost, align_penalty 子项
- 保留原有接口兼容性

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 5: 改造 SimpleLinear 添加子项

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`

- [ ] **Step 1: 定位 LinearFunc 函数**

找到 `LinearFunc` 函数（约在第 98-109 行）

- [ ] **Step 2: 改造 LinearFunc 填充子项**

```cpp
ge::Status LinearFunc(const std::map<std::string, float> &param_map,
                      const std::vector<Expr> &dims, const Expr &stride, Expr &res, PerfOutputInfo &perf_res) {
  (void)stride;
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  GE_ASSERT_TRUE(param_map.find("k") != param_map.end(), "Param k not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("b") != param_map.end(), "Param b not found in param_map.");

  Expr k = CreateExpr(param_map.at("k"));
  Expr b = CreateExpr(param_map.at("b"));
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });

  // 子项: base_cost = k * data_size + b
  Expr base_cost = k * dim_product + b;
  AddSubItemToPerfInfo(perf_res, "base_cost", base_cost);

  res = base_cost;
  return ge::SUCCESS;
}

// 保留原有接口
ge::Status LinearFunc(const std::map<std::string, float> &param_map,
                      const std::vector<Expr> &dims, const Expr &stride, Expr &res) {
  PerfOutputInfo dummy_perf;
  return LinearFunc(param_map, dims, stride, res, dummy_perf);
}
```

- [ ] **Step 3: 更新 kModelMap 函数指针类型**

需要修改函数签名，但这会影响较大，先跳过，改为在调用处传递 `perf_res`。

- [ ] **Step 4: 编译验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target att_api_perf_utils 2>&1 | tail -30`

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp
git commit -m "feat(att): 改造 LinearFunc 添加 base_cost 子项

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 6: 改造 LoadStoreStrideV2Func 添加子项

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`

- [ ] **Step 1: 定位 LoadStoreStrideV2Func 函数**

找到 `LoadStoreStrideV2Func` 函数（约在第 241-263 行）

- [ ] **Step 2: 改造函数填充子项**

```cpp
ge::Status LoadStoreStrideV2Func(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                                 const Expr &stride, Expr &res, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  const auto k_iter = param_map.find("k");
  const auto u_iter = param_map.find("u");
  GE_ASSERT_TRUE(k_iter != param_map.end(), "Param k not found in param_map.");
  GE_ASSERT_TRUE(u_iter != param_map.end(), "Param u not found in param_map.");

  Expr k = CreateExpr(k_iter->second);
  Expr upper_val = CreateExpr(u_iter->second);

  int32_t block_count_idx = static_cast<int32_t>(ParseOptionalFloatParam(param_map, "block_count_idx", 0.0f));
  Expr block_count = CalculateBlockCountByIndex(dims, block_count_idx);

  // 子项1: block_count
  AddSubItemToPerfInfo(perf_res, "block_count", block_count);

  Expr stride_used = LimitedStrideUpperBound(stride * GetDataTypeSizeExpr(param_map), upper_val);

  // 子项2: stride_used
  AddSubItemToPerfInfo(perf_res, "stride_used", stride_used);

  res = ge::sym::Mul(k, ge::sym::Mul(block_count, stride_used));

  // 子项3: stride_cost
  AddSubItemToPerfInfo(perf_res, "stride_cost", res);

  GELOGD(
      "LoadStoreStrideV2: dims[%s], k=%s, block_count=%s, block_count_idx=%d, "
      "stride_used=%s, data_type_size=%s, res=%s",
      GetVecString(dims).c_str(), Str(k).c_str(), Str(block_count).c_str(), block_count_idx,
      Str(stride_used).c_str(), Str(GetDataTypeSizeExpr(param_map)).c_str(), Str(res).c_str());

  return ge::SUCCESS;
}

// 保留原有接口
ge::Status LoadStoreStrideV2Func(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                                 const Expr &stride, Expr &res) {
  PerfOutputInfo dummy_perf;
  return LoadStoreStrideV2Func(param_map, dims, stride, res, dummy_perf);
}
```

- [ ] **Step 3: 改造 LoadStoreStrideV2WithPenaltyFunc**

```cpp
ge::Status LoadStoreStrideV2WithPenaltyFunc(const std::map<std::string, float> &param_map,
                                             const std::vector<Expr> &dims,
                                             const Expr &stride, Expr &res, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  const auto k_iter = param_map.find("k");
  const auto u_iter = param_map.find("u");
  GE_ASSERT_TRUE(k_iter != param_map.end(), "Param k not found in param_map.");
  GE_ASSERT_TRUE(u_iter != param_map.end(), "Param u not found in param_map.");

  int32_t block_count_idx = static_cast<int32_t>(ParseOptionalFloatParam(param_map, "block_count_idx", 0.0f));
  float penalty_coeff = ParseOptionalFloatParam(param_map, "penalty_coeff", 0.0f);

  ge::Status status = LoadStoreStrideV2Func(param_map, dims, stride, res, perf_res);
  GE_ASSERT_TRUE(status == ge::SUCCESS, "LoadStoreStrideV2Func failed.");

  Expr stride_used = LimitedStrideUpperBound(stride * GetDataTypeSizeExpr(param_map), CreateExpr(u_iter->second));
  Expr penalty = CalculateStridePenalty(block_count_idx, stride_used, penalty_coeff);

  // 子项: stride_penalty
  AddSubItemToPerfInfo(perf_res, "stride_penalty", penalty);

  res = ge::sym::Add(res, penalty);

  GELOGD("LoadStoreStrideV2WithPenalty: penalty_coeff=%f, penalty=%s, final_res=%s", penalty_coeff,
         Str(penalty).c_str(), Str(res).c_str());

  return ge::SUCCESS;
}
```

- [ ] **Step 4: 编译验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target att_api_perf_utils 2>&1 | tail -30`

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp
git commit -m "feat(att): 改造 LoadStoreStrideV2Func 添加子项

- 添加 block_count, stride_used, stride_cost, stride_penalty 子项

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 7: 改造 StoreFunc 添加子项

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`

- [ ] **Step 1: 定位 StoreFunc 函数**

找到 `StoreFunc` 函数（约在第 330-354 行）

- [ ] **Step 2: 改造 StoreFunc 填充子项**

```cpp
ge::Status StoreFunc(const std::map<std::string, float> &param_map,
                     const std::vector<Expr> &dims, const Expr &stride, Expr &res, PerfOutputInfo &perf_res) {
  (void)stride;
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  GE_ASSERT_TRUE(param_map.find("h") != param_map.end(), "Param h not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("ak") != param_map.end(), "Param ak not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("ab") != param_map.end(), "Param ab not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("bk") != param_map.end(), "Param bk not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("bb") != param_map.end(), "Param bb not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("data_type_size") != param_map.end(), "Param data_type_size not found in param_map.");

  Expr h = CreateExpr(param_map.at("h"));
  Expr ak = CreateExpr(param_map.at("ak"));
  Expr ab = CreateExpr(param_map.at("ab"));
  Expr bk = CreateExpr(param_map.at("bk"));
  Expr bb = CreateExpr(param_map.at("bb"));
  Expr data_type_size = CreateExpr(static_cast<int32_t>(param_map.at("data_type_size")));
  Expr blocklen = ge::sym::Mul(dims[dims.size() - 1UL], data_type_size);
  Expr blockcount = accumulate(dims.begin(), dims.end() - 1, CreateExpr(1), [](Expr a, Expr b) { return a * b; });

  // 子项1: blocklen
  AddSubItemToPerfInfo(perf_res, "blocklen", blocklen);

  // 子项2: block_count
  AddSubItemToPerfInfo(perf_res, "block_count", blockcount);

  GELOGD("Special case for store. Blocklen = [%s]Byte, Blockcount = [%s].",
         Str(blocklen).c_str(), Str(blockcount).c_str());

  Expr blockdim = CreateExpr("block_dim");
  Expr a = ak * blockdim + ab;
  Expr b = bk * blockdim + bb;

  Expr block_cost = (a * blocklen + b) * blockcount;

  // 子项3: block_cost
  AddSubItemToPerfInfo(perf_res, "block_cost", block_cost);

  // 子项4: head_cost
  AddSubItemToPerfInfo(perf_res, "head_cost", h);

  res = block_cost + h;
  return ge::SUCCESS;
}

// 保留原有接口
ge::Status StoreFunc(const std::map<std::string, float> &param_map,
                     const std::vector<Expr> &dims, const Expr &stride, Expr &res) {
  PerfOutputInfo dummy_perf;
  return StoreFunc(param_map, dims, stride, res, dummy_perf);
}
```

- [ ] **Step 3: 编译验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target att_api_perf_utils 2>&1 | tail -30`

- [ ] **Step 4: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp
git commit -m "feat(att): 改造 StoreFunc 添加子项

- 添加 blocklen, block_count, block_cost, head_cost 子项

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 8: 集成到日志输出

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_model_info/expr_gen/pipe_perf_expr.cpp`

- [ ] **Step 1: 找到日志输出位置**

在 `pipe_perf_expr.cpp` 中找到 `UpdatePerfRes` 或 `GetNodePerf` 函数的日志输出

- [ ] **Step 2: 添加紧凑型日志输出**

在 `UpdatePerfRes` 函数中添加子项日志：

```cpp
ge::Status UpdatePerfRes(const NodeInfo &node, const PerfOutputInfo &perf_res, std::map<PipeType, Expr> &node_perf,
                         std::map<Expr, TernaryOp, ExprCmp> &ternary_ops, bool tail_shape) {
  NodeExprId node_expr_id = BuildNodeExprId(node);
  std::string annotation = tail_shape ? "_tail" : "";
  // ... existing code ...

  GELOGI("Processing performance formula for node type %s, expr prefix: %s, full desc: %s",
         node.node_type.c_str(), node_expr_id.GetExprVarPrefix().c_str(),
         node_expr_id.GetVarPrefix().c_str());

  // 新增：输出紧凑型子项日志
  if (!perf_res.sub_items.empty()) {
    std::string compact_str = PerfInfoToCompactString(perf_res);
    GELOGI("[PERF] %s[%s]: %s", node.name.c_str(), node.node_type.c_str(), compact_str.c_str());
  }

  // ... existing code ...
}
```

- [ ] **Step 3: 编译验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target att_pipe_perf_expr 2>&1 | tail -30`

- [ ] **Step 4: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/gen_model_info/expr_gen/pipe_perf_expr.cpp
git commit -m "feat(att): 集成子项紧凑型输出到日志

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 9: 集成到代码注释生成

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/tiling_code_gen_impl.cpp`

- [ ] **Step 1: 找到 GenVariableAnnotation 函数**

在 `tiling_code_gen_impl.cpp` 中找到 `GenVariableAnnotation` 函数（约在第 1483 行）

- [ ] **Step 2: 修改注释生成逻辑**

在处理 `_perf` 变量时，使用 `ToExpandedString`：

```cpp
ge::Status TilingCodeGenImpl::GenVariableAnnotation(const ArgsManager &args_manager) {
  const std::string tiling_id = std::to_string(args_manager.GetTilingCaseId());
  std::string annotations;
  // ... existing code for tensor names ...

  // 输出性能相关变量
  if (const auto &ternary_ops = args_manager.GetTernaryOps(); !ternary_ops.empty()) {
    annotations += " Exe time & Perf time used for tiling case " + tiling_id + " is:\n";
    for (const auto &[fst, snd] : ternary_ops) {
      std::string variable_name = Str(fst);
      const bool is_perf = CheckPerf("_perf", variable_name);
      const bool is_exe_time = CheckPerf("_exe_time", variable_name);
      const bool is_contrib = CheckPerf("_contrib", variable_name);
      if (!is_perf && !is_exe_time && !is_contrib) {
        continue;
      }

      // 获取子项信息
      const auto &sub_items = snd.GetSubItems();  // 需要在 TernaryOp 中添加 GetSubItems 方法
      std::string display_name = variable_name;

      if (is_perf && !sub_items.empty()) {
        // 使用展开型格式输出
        std::string expanded = PerfInfoToExpandedString(snd, display_name);
        if (!expanded.empty()) {
          annotations += expanded;
          continue;
        }
      }

      // 原有逻辑...
      std::string var_preamble;
      std::string ternary_expr;
      snd.DecomposeNamedVars(variable_name, var_preamble, ternary_expr);
      // ... existing code ...
    }
  }
  // ... rest of function ...
}
```

- [ ] **Step 3: 编译验证**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target att_tiling_code_gen 2>&1 | tail -30`

- [ ] **Step 4: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/generator/tiling_code_gen_impl.cpp
git commit -m "feat(att): 集成子项展开型输出到代码注释生成

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 10: 集成测试验证

**Files:**
- Modify: `tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items.cpp`

- [ ] **Step 1: 添加集成测试**

```cpp
TEST_F(UTestPerfSubItems, test_loadstore_func_sub_items) {
  std::vector<att::TensorShapeInfo> input_shapes;
  att::TensorShapeInfo input;
  input.data_type = "float16";
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::GM;
  input.dims.push_back(CreateExpr(1024));
  input.dims.push_back(CreateExpr(1));
  input_shapes.emplace_back(input);

  std::map<std::string, float> param_map = {
    {"h", 27.01f}, {"a", 9.9074f}, {"b", 15.8960f}, {"hl", 0.0f}, {"data_type_size", 2.0f}
  };

  Expr res;
  PerfOutputInfo perf_res;
  EXPECT_EQ(LoadStoreFunc(param_map, input.dims, CreateExpr(0), res, false, perf_res), ge::SUCCESS);

  // 验证子项存在
  EXPECT_TRUE(perf_res.sub_items.count("data_size") > 0);
  EXPECT_TRUE(perf_res.sub_items.count("throughput") > 0);
  EXPECT_TRUE(perf_res.sub_items.count("base_cycles") > 0);
  EXPECT_TRUE(perf_res.sub_items.count("head_cost") > 0);
  // hl=0 时 align_penalty 应被过滤
  EXPECT_TRUE(perf_res.sub_items.count("align_penalty") == 0);

  // 验证紧凑型输出
  std::string compact = PerfInfoToCompactString(perf_res);
  std::cout << "LoadStoreFunc Compact: " << compact << std::endl;
  EXPECT_TRUE(compact.find("base_cycles") != std::string::npos);
  EXPECT_TRUE(compact.find("head_cost") != std::string::npos);
}

TEST_F(UTestPerfSubItems, test_linear_func_sub_items) {
  std::vector<Expr> dims = {CreateExpr(1024)};
  std::map<std::string, float> param_map = {{"k", 0.0077f}, {"b", 20.0153f}};

  Expr res;
  PerfOutputInfo perf_res;
  EXPECT_EQ(LinearFunc(param_map, dims, CreateExpr(0), res, perf_res), ge::SUCCESS);

  EXPECT_TRUE(perf_res.sub_items.count("base_cost") > 0);
  std::cout << "LinearFunc base_cost: " << Str(perf_res.sub_items["base_cost"]) << std::endl;
}
```

- [ ] **Step 2: 运行完整测试**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && cmake --build . --target test_perf_sub_items && ./tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items`

Expected: 8 tests passed

- [ ] **Step 3: 运行现有测试确保无回归**

Run: `cd /home/zhangshengjie/code/GE3/ge/build && ctest -R test_ascendc_api_perf -V`

Expected: All existing tests pass

- [ ] **Step 4: Commit**

```bash
git add tests/autofuse/ut/att/testcase/gen_model_info/api_perf_register/test_perf_sub_items.cpp
git commit -m "test(att): 添加 LoadStoreFunc 和 LinearFunc 集成测试

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## 执行顺序总结

1. **Task 1**: 扩展 `PerfOutputInfo` 结构体
2. **Task 2**: 实现 `AddSubItem` 方法
3. **Task 3**: 实现格式化输出方法
4. **Task 4**: 改造 `LoadStoreFunc`
5. **Task 5**: 改造 `LinearFunc`
6. **Task 6**: 改造 `LoadStoreStrideV2Func`
7. **Task 7**: 改造 `StoreFunc`
8. **Task 8**: 集成到日志输出
9. **Task 9**: 集成到代码注释生成
10. **Task 10**: 集成测试验证

---

**文档版本**：v1.0
**创建日期**：2025-03-21
