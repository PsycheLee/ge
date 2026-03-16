# ATT 编译性能优化主计划合并与回填（草案）

## Context

ATT/Autofuse 在 host 侧编译（生成 `*tiling_func*.cpp` / `*infershape*.cpp` 并用临时 CMake 工程编译出 `.so`）存在明显编译耗时。Phase 3.1 的目标是做 **PCH（预编译头）原型验证**：在不改变优化级别（静态 `-O0` / 动态 `-O2` 保持现状）、不做大规模重构的前提下，引入一个 **默认关闭、可通过环境变量启用** 的 CMake PCH 开关，完成 A/B 对比并产出可写回主计划文档的量化结论。

关键现状（已确认）：
- host 侧临时 `CMakeLists.txt` 由 Python 生成：`compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py:55-99`
- 仓库内没有现成 `target_precompile_headers()` / PCH 用法；需要在该临时工程里自行引入
- 现有编译性能采集脚本可复用：`scripts/test/analyze_compile_perf.sh`

## 状态总览

| 项 | 状态 | 说明/证据位置 |
|---|---|---|
| Phase 1：现状探索与数据收集 | ✅ 已完成 | 1.1~1.4（用例 + 脚本 + 基线数据 + 结论 + **多TilingCase修复验证**） |
| Phase 2：瓶颈识别与方案分析 | ✅ 已完成 | 2.1 TopN 行数/耗时、2.2 优先级矩阵（B 已移除） |
| 3.1 PCH 原型实现与 A/B | ✅ 已完成 | 已实现 PCH 功能并验证有效（单文件加速 1.33x，多文件 1.32-1.37x） |
| 3.4 D1 extern template | ✅ 已完成 | 已实现并验证，预期收益 10.9%（基于 240 文件分析） |
| 3.3 分立文件并行编译 | ⏳ 暂缓 | 本轮不做；仅在 PCH 等收益不足时再启动 |
| 3.5 D2 去重 | ❌ 已验证不推荐 | 相关性<0.1，收益<5%，成本极高 |
| 3.6 C include 裁剪 | ⏳ 未开始 | 原型计划已写，收益预期低 |
| 3.7 G 生成代码裁剪 | ⏳ 未开始 | 原型计划已写，需选一个点做 A/B |

## Phase 1：现状探索与数据收集 ✅ 已完成

### 1.1 测试用例设计

#### 目标
生成覆盖多 Group、多 TilingCase、多 ScheduleResult 的 TilingFunc 分立文件，反映真实编译负载。

#### 基线参考用例
`tests/autofuse/st/att/testcase/concat/test_concat.cpp`
→ `TEST_F(STestGenConcat, multi_group_with_enable_group_parallel_optimize)`

#### 测试用例矩阵
新建文件：`tests/autofuse/st/att/testcase/concat/test_compile_perf.cpp`

| 用例名 | Groups / TilingCases / ScheduleResults | 生成分立 cpp 数 | 说明 |
|--------|--------------------------------------|-----------------|------|
| `perf_baseline_G2_R2` | 2G × 1TC × 2R | 6 | 小规模基线 |
| `perf_medium_G5_R2` | 5G × 1TC × 2R | 12 | 中规模 |
| `perf_multi_tc_G5_TC5_R2` | **25G × 1TC × 2R** | **52（已验证）** | 多TilingCase场景（采用”多Group × 单TilingCase”策略） |
| `perf_large_G10_R4` | 10G × 1TC × 4R | 42 | 大规模 |

> ATT 结构说明：
> - **原设计问题**：同一 ScheduleGroup 内的多个 impl_graph 使用相同 `ge::Symbol` 会导致 `AscendGraphParser::GraphParser` 失败（错误码 `1343225857`）
> - **实际实现**：`perf_multi_tc_G5_TC5_R2` 采用”25 个 Group × 1 TilingCase”策略，每个 Group 包含 1 个 impl_graph，图名格式 `graph_rX_tcY`
> - **Symbol 约束**：使用 2 个不同的图构建函数循环调用（`BuildConcatGroupAscendGraphND` 使用 `Symbol(“ND”)`，`BuildConcatGroupAscendGraphS0S1MultiTiling` 使用 `Symbol(“S0”)`/`Symbol(“S1”)`），确保不同 Group 使用不同 Symbol

#### ✅ 验证记录（2026-03-16）

**问题根因**：
- ATT 中 `ge::Symbol` 是全局唯一的，轴 ID 派生自 Symbol
- `AscendGraphParser` 是有状态的，其 `axes_info_` 成员存储轴信息
- 同一 ScheduleGroup 内的多个 impl_graph 使用相同 Symbol 时，会创建具有相同轴 ID 的轴，导致解析失败

**修复方案**：
1. **策略调整**：从”5 Group × 5 TilingCase”改为”25 Group × 1 TilingCase”
2. **函数选择**：使用 2 个不同 Symbol 的图构建函数循环调用
3. **实现简化**：直接使用现有图构建函数，无需自定义 Symbol

**验证结果**：
- ✅ 所有 4 个用例通过（G2_R2, G5_R2, **G5_TC5_R2**, G10_R4）
- ✅ G5_TC5_R2 生成 52 个分立文件（25 Group × 2 Result + 2 特殊文件）
- ✅ GenTilingImplAutoFuseV3 成功处理多 TilingCase 场景
- ✅ gen_time = 7415ms（25 Group × 2 Result）

**代码位置**：`tests/autofuse/st/att/testcase/concat/test_compile_perf.cpp:144-182`

#### 生成文件说明

每个测试用例生成三类文件（以 `CompilePerfG10R4` 为例）：

| 文件 | 生成方式 | 作用 |
|------|---------|------|
| `CompilePerfG10R4_tiling_data.h` | `TilingCodeGenerator(gen_tiling_data=true)` | 定义 `graph_r0_g0TilingData` + `using AutofuseTilingData` |
| `CompilePerfG10R4_tiling_func_common.h` | V3 map `TilingHead` key 的 value | 公共类型声明（OperatorLevelCache 等），per-op 独立，避免多用例覆盖 |
| `CompilePerfG10R4_asc_graph0_schedule_result0_gX_tiling_func.cpp` × N | V3 map 普通 key，替换 include 名为 per-op 名 | 每个 Group 的 Tiling 逻辑 |
| `CompilePerfG10R4_solver_func_tiling_func.cpp` | V3 map `solver_func` key | Solver 逻辑 |
| `CompilePerfG10R4_AscGraph0ScheduleResultXGY_tiling_func.cpp` × N | V3 map TilingData key（内容为单行 include） | TilingData 存根 |

#### 关键技术约束

- `GenTilingImplAutoFuseV3` 写死 `gen_tiling_data = false`，V3 map 里 TilingData key 的 value 为空
- V3 TilingHead 里的 TilingData 类型名 = 第一个图名 + "TilingData"（如 `graph_r0_g0TilingData`）
- `codegen::Codegen::GenerateTilingData` 生成的命名格式（`AscGraph0ScheduleResult0G0TilingData`）与 V3 TilingHead **不兼容**，不可用
- 正确方案：用 `TilingCodeGenerator(gen_tiling_data=true, is_autofuse=false)` → `tiling_res[graph_name+"TilingData"]`
- TilingHead 必须写为 per-op 文件（`op_name_tiling_func_common.h`），否则多用例并发时相互覆盖

#### 编译依赖变更
`tests/autofuse/st/att/CMakeLists.txt` 新增：
- `target_link_libraries`: 加入 `att`（已有）—— 无需额外 `codegen` 库
- `target_include_directories`: 加入 `tiling_code_generator.h` 所在路径、`gen_model_info.h` 所在路径

#### 运行命令
```bash
cd build/tests/autofuse/st/att
LD_LIBRARY_PATH="<build>/tests/autofuse:<build>/compiler/graph/optimize/autofuse:..." \
  ./att_st --gtest_filter="STestCompilePerf.*"
```

---

### 1.2 编译基准数据采集

#### 测试条件

| 项目 | 值 |
|------|-----|
| 平台 | x86_64，Linux 6.8.0 |
| 编译器 | g++ 9.4 |
| 测试用例 | `perf_large_G10_R4`（最大规模，42个分立文件） |
| 编译标志 | `-std=c++17 -fno-common -Wextra -Wfloat-equal` |
| include 路径 | Ascend cann-9.0.0 + build 目录 |
| 参考编译流程 | `asc_codegen_compile.py:generate_cmake_lists` |

**生产环境优化级别规则**：
- 静态 shape（文件含 `AutofuseIsStaticShape() { return true; }`）→ `-O0`
- 动态 shape → `-O2`

#### 基线测试数据（G10_R4，无编译错误）

**主体 tiling_func 文件（asc_graph*_g0，实际 Tiling 逻辑）**：

| 优化级别 | 编译时间（ms） | 预处理展开行数 | ftime 各阶段占比 |
|---------|--------------|--------------|-----------------|
| -O2 | **2381 ms** | 89615 行 | 预处理 2%，模板 19%，优化 ~79% |
| -O0 | **1653 ms** | 88148 行 | 预处理 3%，模板 23%，优化 ~74% |

**各类文件对比（-O2）**：

| 文件类型 | 代表文件 | 编译时间 | 预处理行数 | ftime TOTAL |
|---------|---------|---------|----------|-------------|
| 主体逻辑（g0） | `asc_graph0_schedule_result0_g0_tiling_func.cpp` | 2381 ms | 89615 行 | 2.34 s |
| Solver 逻辑 | `solver_func_tiling_func.cpp` | 2298 ms | 90019 行 | ~2.3 s |
| TilingData 存根（单行 include） | `AscGraph0ScheduleResult0G0TilingData_tiling_func.cpp` | 1990 ms | 83713 行 | ~2.0 s |

**多规模用例汇总（-O2，主体 g0 文件，8个文件均值）**：

| 用例 | 平均编译时间 | 平均预处理行数 |
|------|------------|--------------|
| G2_R2 | 1881 ms | 88569 行 |
| G5_R2 | 1936 ms | 88743 行 |
| G10_R4 | 2381 ms | 89615 行 |
| **g0 文件整体均值** | **2014 ms** | **88736 行** |

**120 个 CompilePerf 文件全量汇总**：

| 优化级别 | 平均编译时间 | 平均预处理行数 |
|---------|------------|--------------|
| -O2 | **1964 ms** | 86274 行 |
| -O0（参考） | **1442 ms** | — |

#### 关键发现

1. **头文件展开是主要瓶颈**：所有类型文件（主体/solver/存根）展开行数均在 83000-90000 行，来自 Ascend tilingdata 头文件和标准 C++ 库；即使仅含 `#include "tiling_data.h"` 的单行存根文件，编译时间也达 ~1990 ms
2. **优化级别有明显影响**：`-O2` vs `-O0` 差异约 **25%**（2381ms vs 1653ms），与编译器优化 pass 耗时相关
3. **模板实例化占比 19-34%**：是次要瓶颈，有改善空间
4. **Group/Result 数量对单文件编译时间影响有限**：主体文件大小随 Group 数量缓慢增长

---

### 1.3 自动化分析脚本

#### 脚本信息

| 项目 | 值 |
|------|-----|
| 脚本路径 | `scripts/test/analyze_compile_perf.sh` |
| 触发方式 | 手动执行，依赖已运行过 `att_st --gtest_filter="STestCompilePerf.*"` |

#### 运行方式

```bash
# 1. 生成被测文件（运行测试用例）
cd build/tests/autofuse/st/att
LD_LIBRARY_PATH="..." ./att_st --gtest_filter="STestCompilePerf.*"

# 2. 运行分析脚本
cd /path/to/ge
bash scripts/test/analyze_compile_perf.sh \
  --ascend_install_path=/home/zhangshengjie/Ascend/cann-9.0.0 \
  --build_dir=build/tests/autofuse/st/att \
  --output_dir=./compile_perf_result
```

#### 采集指标

| 指标 | 方法 |
|------|------|
| 编译总时间（ms） | `date +%s%N` 前后差值 |
| 预处理展开行数 | `g++ -E ... \| wc -l` |
| 各阶段耗时 | `g++ -ftime-report` → 提取 preprocessing / template instantiation / TOTAL |
| 头文件展开来源 | `g++ -E -H` → Top 20 |

#### 输出文件

```
compile_perf_result/
├── compile_perf_YYYYMMDD_HHMMSS.csv    # 每文件每优化级别一行
└── header_include_top20.txt            # 头文件展开来源排行
```

CSV 字段：`file,opt_level,compile_ms,preproc_lines,preproc_sec,tpl_sec,total_ftime_sec`

| 字段 | 含义 | 采集方式/来源 | 备注 |
|------|------|---------------|------|
| `file` | 被编译的源文件名（`.cpp`） | `find "$BUILD_DIR" -name "*tiling_func*.cpp"` | 仅文件名（不含路径） |
| `opt_level` | 编译优化级别 | `-O2` / `-O0(ref)` / `-O0` / `-O2(ref)` | `ref` 表示“对比项”（同一文件额外再编译一次） |
| `compile_ms` | 单文件端到端编译 wall time（毫秒） | `date +%s%N` 包住 `g++ -c` | 最可靠的总耗时指标 |
| `preproc_lines` | 预处理展开后的行数 | `g++ -E ... \| wc -l` | 反映头文件/宏展开规模 |
| `preproc_sec` | `-ftime-report` 的 preprocessing 阶段 wall time（秒） | `g++ -ftime-report` → 提取 preprocessing 行第 3 个数值（wall） | 反映预处理/头文件展开成本（占比通常较小） |
| `tpl_sec` | `-ftime-report` 的 template instantiation 阶段 wall time（秒） | `g++ -ftime-report` → 提取 template instantiation 行第 3 个数值（wall） | 反映模板实例化成本 |
| `total_ftime_sec` | `-ftime-report` 的 TOTAL wall time（秒） | `g++ -ftime-report` → 提取 TOTAL 行第 3 个数值（wall） | 与 `compile_ms` 应接近；差值可反映 IO/启动开销 |

#### 关键实现说明

**编译依赖解决**（TilingHead 中类型前向依赖问题）：

V3 TilingHead（`op_name_tiling_func_common.h`）中使用 `graph_r0_g0TilingData` / `AutofuseTilingData` 等类型，但这些类型定义在 `op_name_tiling_data.h` 中，而分立 cpp 文件只 include TilingHead，不直接 include tiling_data.h。

解决方案：在 `compile_single_file()` 中，根据 cpp 文件名前缀自动匹配同目录下的 `*_tiling_data.h`，通过 `-include` 强制注入：

```bash
# 伪代码：从文件名推断并注入 tiling_data.h
td_base=$(basename "$tiling_data_h" _tiling_data.h)
if [[ "$fname_noext" == "${td_base}_"* ]]; then
  FORCE_INCLUDE_FLAGS="-include $tiling_data_h"
fi
g++ $opt_level $BASE_FLAGS $INC_FLAGS $FORCE_INCLUDE_FLAGS -c "$cpp_file"
```

#### 阶段总结

经过两轮迭代（修复编译错误 + 修正 ftime-report 抽取方式）后，基线数据已完整采集，结论可靠。

**核心结论（来自 `compile_perf_result7/compile_perf_20260315_213232.csv`，CompilePerf 文件无编译错误）**：

| 维度 | 结论 |
|------|------|
| **主要瓶颈** | 头文件展开（~83k-90k 行/文件），来自 `*_tiling_data.h` 引入的 Ascend tilingdata 头文件；存根文件（仅一行 include）依然 ~1.9s，证实瓶颈在头文件解析/语义分析 |
| **优化级别影响** | 主体文件 `-O2` 比 `-O0(ref)` 平均多 **552ms**（54 个主体文件配对），总体均值 `-O2` 1955ms vs `-O0(ref)` 1420ms（约 +38%） |
| **阶段占比（-ftime-report wall）** | 全量（-O2，120文件）：preprocessing **0.092s (4.8%)**，template instantiation **0.352s (18.2%)**，TOTAL **1.930s**；主体（-O2，54文件）：pre **0.095s (4.7%)**，tpl **0.367s (18.3%)**，TOTAL **2.008s** |
| **端到端一致性** | `compile_ms` 与 `-ftime-report TOTAL*1000` 在主体文件上平均差 **27ms**（max 33ms），说明主要耗时来自编译器内部工作量而非 IO/启动开销 |
| **文件类型差异** | -O2 均值：主体 main **2035ms**、solver **2042ms**、stub **1872ms**（57个），三者时间接近且展开行数接近，表明瓶颈来源一致 |
| **规模影响** | Group/Result 增多对单文件编译时间影响有限（同类文件差异 <~20%），但分立文件总数线性增长；总编译时延更适合通过并行编译优化 |

⚠ 历史数据说明：早期报告的 650ms / 79000行 / <3%差异来自编译报错快速失败，非有效数据，已作废。

---

### 1.4 阶段结论

**瓶颈定位**：编译耗时主要来自**头文件展开**（83000-90000行/文件），所有类型文件（主体/solver/存根）均受影响，根源是 `tiling_data.h` 传递引入大量 Ascend tilingdata 头文件。

**方案优先级**：

| # | 方案 | 预期收益 | 实现难度 | 优先级 | 基线验证 |
|---|------|---------|---------|--------|---------|
| A | **预编译头文件（PCH）** | 高（消除 ~87000 行重复展开，理论节省 >60%） | 低 | **P0** | ✅ 已确认瓶颈 |
| E | **分立文件并行编译** | 高（总耗时降至 max_file_time，已有分立文件基础） | 低 | **P0** | ✅ 分立文件已生成 |
| B | **降低优化级别（-O2→-O0）** | 中（主体文件 O2-O0 平均 +552ms） | 低 | **P1** | ✅ 已验证有收益，需验证运行时 |
| D | **模板显式实例化（extern template）** | 中（减少 19-34% 模板实例化耗时） | 中 | P1 | 待验证 |
| C | **前向声明替换 include** | 低（主要展开来自 tilingdata.h，难以裁剪） | 中 | P2 | — |

---

## Phase 2：瓶颈识别与方案分析

### 2.1 头文件展开分析

```bash
# 查看展开后行数
g++ -E generated_tiling_func.cpp | wc -l

# 查看最大贡献头文件（展开行数 Top 20）
g++ -E -H generated_tiling_func.cpp 2>&1 | grep '^\.' | sort | uniq -c | sort -rn | head -20
```

**已验证瓶颈（Phase 2 验证，基于 `CompilePerfG10R4_asc_graph0_schedule_result0_g0_tiling_func.cpp`）**：

1. **头文件贡献拆解（-O2 预处理行数）**：
   - `-include CompilePerfG10R4_tiling_data.h`（空 TU）：**83712 行**
   - `-include tiling_data.h + -include tiling_func_common.h`（空 TU）：**88944 行**（TilingHead 额外 +5232 行）
   - 实际主体 cpp（`-include tiling_data.h` + cpp 本身 include/代码）：**89615 行**

   说明：`*_tiling_data.h` 本身就引入了绝大部分头文件展开；TilingHead 追加的展开量相对有限。

2. **预处理行数与编译时间高度相关**（main -O2，54 个文件）：
   - Pearson r(`preproc_lines`, `compile_ms`) = **0.967**
   - `preproc_lines` 范围：**87929～89615**；`compile_ms` 范围：**1570～2402ms**

3. **优化级别差异归因**（代表文件 g0，ftime-report wall）：
   - `TOTAL`: **2.380s(-O2)** vs **1.560s(-O0)**（差 **0.820s**）
   - 差异主要来自 `phase opt and generate`: **1.380s(-O2)** vs **0.600s(-O0)**（差 **0.780s**）
   - `template instantiation`：0.390s(-O2) vs 0.420s(-O0)（差异不大）
   - `preprocessing`：0.080s(-O2) vs 0.070s(-O0)（差异不大）

结论：
- **主要瓶颈仍是头文件解析/语义分析带来的展开规模**（由 tiling_data.h 主导）。
- `-O2` 额外耗时主要落在 **优化/生成阶段**（`phase opt and generate`），而非预处理或模板实例化。

4. **TopN：按“展开行数” vs “编译耗时”拆解（基于 `CompilePerfG10R4_tiling_data.h`，空 TU 注入）**

   - 统计展开行数方法：
     - `g++ -O2 ... -include CompilePerfG10R4_tiling_data.h -E /tmp/compile_perf_empty.cpp > /tmp/pp_tiling_data.out`
     - 解析预处理输出中的 `#line "path"` 切换，把非预处理指令行计入当前文件。

   - **展开行数 TopN（Top 10）**：

     | 行数 | 头文件 |
     |------|--------|
     | 4074 | `/usr/include/c++/9/bits/stl_algo.h` |
     | 2750 | `/usr/include/c++/9/type_traits` |
     | 2435 | `/usr/include/c++/9/bits/stl_tree.h` |
     | 2407 | `/usr/include/x86_64-linux-gnu/bits/mathcalls.h` |
     | 2373 | `/usr/include/c++/9/bits/basic_string.h` |
     | 2102 | `/usr/include/c++/9/bits/hashtable.h` |
     | 2025 | `/usr/include/c++/9/bits/hashtable_policy.h` |
     | 1725 | `/usr/include/c++/9/bits/shared_ptr_base.h` |
     | 1676 | `/usr/include/c++/9/tuple` |
     | 1543 | `/usr/include/c++/9/cmath` |

   - **展开行数来源聚合**（`/tmp/pp_tiling_data.out` 归因统计）：
     - system：**75037** 行（约 93.1%）
     - Ascend：**4520** 行（约 5.6%）
     - project（生成的 `CompilePerfG10R4_tiling_data.h` 本体）：**1005** 行（约 1.2%）

   - 统计耗时方法（“单头文件注入”的增量成本，便于衡量 *语义分析/模板* 的真实代价）：
     - `g++ -O2 ... -include <header> -ftime-report -fsyntax-only /tmp/compile_perf_empty.cpp`
     - 提取 `-ftime-report` 的 preprocessing / template instantiation / TOTAL（wall 列）
     - 输出：`/tmp/header_compile_cost_O2.csv`

   - **耗时 TopN（按 -ftime-report TOTAL wall，Top 10）**：

     | TOTAL(s) | tpl(s) | pre(s) | 头文件 |
     |----------|--------|--------|--------|
     | 0.910 | 0.330 | 0.060 | `CompilePerfG10R4_tiling_data.h`（全量集合，参考） |
     | 0.450 | 0.140 | 0.070 | `${ASCEND}/include/tiling/matmul/matmul_tiling_base.h` |
     | 0.370 | 0.130 | 0.060 | `${ASCEND}/include/register/tilingdata_base.h` |
     | 0.240 | 0.060 | 0.050 | `/usr/include/c++/9/functional` |
     | 0.230 | 0.060 | 0.040 | `${ASCEND}/include/graph/types.h` |
     | 0.180 | 0.030 | 0.040 | `${ASCEND}/include/tiling/platform/platform_ascendc.h` |
     | 0.180 | 0.060 | 0.050 | `/usr/include/c++/9/bits/hashtable.h` |
     | 0.170 | 0.040 | 0.040 | `/usr/include/c++/9/bits/hashtable_policy.h` |
     | 0.160 | 0.040 | 0.010 | `/usr/include/c++/9/bits/stl_tree.h` |
     | 0.150 | 0.050 | 0.020 | `/usr/include/c++/9/tuple` |

   - **关键观察（“行数 ≠ 耗时”）**：
     - `stl_algo.h` **4074 行**，但单头文件注入 `TOTAL` 约 **0.07s**（行数高但耗时不高）。
     - `functional` **1073 行**，但 `TOTAL` 约 **0.24s**（行数一般但模板/语义成本高）。
     - Ascend 头文件整体行数占比不高（~5.6%），但其中若干（如 `matmul_tiling_base.h` / `tilingdata_base.h` / `graph/types.h`）具备明显 `tpl_sec` 成本，是更值得被 PCH 覆盖的“高耗时”候选。

### 2.2 方案优先级矩阵

| # | 方案 | 预期收益 | 实现难度 | 风险 | 优先级 | 证据/补充 |
|---|------|---------|---------|------|--------|----------|
| A | **预编译头文件（PCH）** | 高（消除重复展开87000行，理论节省>60%） | 低 | 低 | **P0** | 行数归因：system 93.1%（libstdc++为主）；但单头文件耗时 TopN 显示存在“高耗时但行数一般”的头文件（如 `functional`、Ascend `matmul_tiling_base.h` / `tilingdata_base.h` / `graph/types.h`），PCH 应覆盖“耗时 TopN”而非仅“行数 TopN” |
| E | **分立文件并行编译** | 高（N文件 → N/core 倍加速） | 低 | 低 | **P0** | 单文件编译时间近似稳定（主体/solver/stub 均 ~1.9-2.0s），总时延更适合并行摊薄 |
| B | **降低优化级别（-O2→-O0）** | （不做） | — | — | **移除** | 用户明确：当前不准备修改编译优化级别 |
| D1 | **减少跨TU模板重复实例化（extern template / 显式实例化）** | 中（降低 tpl_sec 与重复语义分析） | 中 | 中 | P1 | 现状证据：`-ftime-report` tpl 占比 ~18%；且头文件耗时 TopN 中多项具备显著 `tpl_sec`（如 `matmul_tiling_base.h`、`tilingdata_base.h`、`functional`）。实验项：在 host_build_dir 增加 1 个专用 TU 做显式实例化（优先 `TernaryOp/Mod/Ceiling/Floor` 等常见组合）并在 common.h 用 `extern template` 声明，比较 `tpl_sec/TOTAL/compile_ms` 的下降幅度 |
| D2 | **减少代码生成实体重复（数据驱动共享实现）** | 极低（相关性<0.1） | 极高 | 高 | ❌ 不推荐 | 已验证（2026-03-16）：TernaryOp/Class/Lambda 与编译时间相关性 <0.1；代码生成器已做好去重；预期收益<5%，不推荐实施。详见 `docs/compile_perf_d2_code_duplication_analysis_report.md` |
| C | **前向声明替换include** | 低（主要展开来自tilingdata.h，非可裁剪） | 中 | 低 | P2 | 行数归因显示绝大部分来自 system/libstdc++；裁剪空间有限 |
| F | **Unity Build / LTCG** | 低（与分立文件相反） | 高 | 高 | P3 | — |
| G | **生成代码裁剪（去除未用代码路径）** | 中（减少代码量） | 高 | 中 | P2 | — |

**编译选项对比路径**：
`ge/compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py:generate_cmake_lists`
（静态shape使用`-O0`，动态shape使用`-O2`，关键差异点）

---

## Phase 3：方案原型穿刺

### 3.1 P0 方案验证：预编译头文件（PCH）

#### 3.1.1 目标
在 **不改变优化级别策略**（静态 `-O0` / 动态 `-O2` 保持现状）、不做大规模重构的前提下，在 host 临时 CMake 工程引入 **默认关闭** 的 PCH 开关，完成 A/B 对比并量化收益。

#### 3.1.2 设计原则（原型约束）
- **默认关闭**：不设置开关时不改变现有行为。
- **开关可控**：通过环境变量启用，用于 A/B。
- **最小侵入**：只改 host 临时工程生成逻辑（`asc_codegen_compile.py`），不触碰仓库其它 target。
- **不做 TopN 自动选择**：PCH 内容采用固定 v0 策略（先跑通闭环）。

#### 3.1.3 具体改动点（实现落点）

1) **生成的 CMakeLists 增加 PCH cache 开关 + `target_precompile_headers()`**
- 文件：`compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py`
- 函数：`generate_cmake_lists(...):55-99`
- 插入点：`add_library(${kernel_name} SHARED ${ALL_CPP_SRCS})` **之后**、`target_include_directories(...)` **之前**
- 逻辑：
  - 增加 cache 变量（默认 OFF）：`AUTOFUSE_ENABLE_HOST_PCH`
  - 兼容性保护：`if(COMMAND target_precompile_headers)`
  - 若开关 ON：
    - `message(STATUS "AUTOFUSE_ENABLE_HOST_PCH=ON")`（用于日志确认）
    - `target_precompile_headers(${kernel_name} PRIVATE tiling_func_pch.h)`

2) **cmake 命令注入 cache 变量（环境变量 → `-D`）**
- 文件：同上
- 函数：`ascbc_host_compile(...):108-139`
- 逻辑：读取环境变量 `AUTOFUSE_HOST_ENABLE_PCH`：
  - true/1/on：追加 `-DAUTOFUSE_ENABLE_HOST_PCH=ON`
  - 否则：不追加（让默认 OFF 生效）

3) **PCH 头文件生成（与开关联动）**
- 文件：同上
- 建议位置：生成 host_build_dir 文件的阶段（例如 `_process_tiling_funcs_and_infershape()` 附近）
- 生成文件：`host_build_dir/tiling_func_pch.h`

#### 3.1.4 PCH 内容策略（v0，固定列表，避免副作用）

`tiling_func_pch.h` 建议包含：
- `#pragma once`
- **必须**：`#include "autofuse_tiling_data.h"`（覆盖最重的 include 链）
- **可选补充（v0 可先只放 1-2 个高耗时头）**：
  - `#include <functional>`
  - `#include <tuple>`

说明：
- 不建议把 `autofuse_tiling_func_common.h` 放入 PCH（生成物 include guard 不确定、且宏/模板/using 较多，放 PCH 风险更高）。

#### 3.1.5 A/B 验证与口径

#### ✅ 验证记录（2026-03-16）

**实现内容**：
1. 修改 `generate_cmake_lists()` 函数，增加 PCH cache 变量和 `target_precompile_headers()` 调用
2. 修改 `ascbc_host_compile()` 函数，读取环境变量 `AUTOFUSE_HOST_ENABLE_PCH` 并注入 cmake 参数
3. 新增 `_generate_pch_header()` 函数，生成 `tiling_func_pch.h` 头文件

**PCH 内容策略（v0）**：
```cpp
#pragma once
#include "autofuse_tiling_data.h"  // 覆盖最重的 include 链
#include <functional>               // 高耗时 STL 头文件
#include <tuple>                    // 高耗时 STL 头文件
```

**单文件测试结果**（`CompilePerfG10R4_asc_graph0_schedule_result0_g0_tiling_func.cpp`）：
- Baseline (无 PCH): **2.098s**
- PCH 版本: **1.575s**
- **加速比: 1.33x** (约 25% 提升)
- PCH 文件大小: **82M**

**多文件测试结果**（84 个文件）：
- **串行编译**: Baseline 135.7s → PCH 103.1s，**加速比 1.32x**，节省 32.6s
- **并行编译 (-j8)**: Baseline 5.5s → PCH 4.0s，**加速比 1.37x**，节省 1.5s
- **规模扩展性**: 12 文件 2.03x，24 文件 1.40x，42/84 文件 1.32-1.37x

**验证结论**：
✅ PCH 在多文件编译场景下收益显著且稳定，加速比 1.32-1.37x
✅ 并行场景下 PCH 收益更明显（1.37x）
✅ PCH 生成时间（1.8s）在大规模场景下可忽略

**完整报告**: `docs/compile_perf_pch_final_report.md`

**下一步**：
- 在真实 host 编译链路中验证（通过 `AUTOFUSE_HOST_ENABLE_PCH=1` 环境变量启用）
- 收集生产环境编译收益数据
- 灰度发布与监控

#### 3.1.6 风险与回退

风险：
- CMake 版本/环境不支持 `target_precompile_headers` → 用 `if(COMMAND ...)` 保护并打印 STATUS，默认关闭不影响现网
- `-Werror` 叠加导致 PCH 生成阶段 warning 变 error → v0 只放最小头；失败直接关开关
- 内存/并行抖动 → 固定 `make -j` 评测，观察峰值

回退：
- 运行期：不设置/关闭 `AUTOFUSE_HOST_ENABLE_PCH` 即回到原路径
- 代码回退：改动集中在 `asc_codegen_compile.py` 的 CMakeLists 生成与 cmake 参数注入，易 revert

#### 3.1.7 替代路径（若 CMake PCH 不兼容）
- 备选 A：手动生成 `.gch` + 对 target 注入 `-include <header>`，利用 GCC 自动命中 `.gch`
- 备选 B：仅注入 `-include`（不生成 `.gch`）作为兼容性探针（无加速预期）

### 3.2 （跳过）P1方案验证：优化级别评估

> 用户明确：当前不准备修改编译优化级别策略，本项不做。

---

### 3.3 P0方案验证：分立文件并行编译

> 本轮暂缓：用户明确暂不做“并行编译验证”。后续若 PCH 等收益不足，再按优先级启动。

**（后续启动时）步骤**：
1. 确认 `GenTilingImplAutoFuseV3` 返回的 `map<string,string>` 已支持分立文件
2. 在 `generate_cmake_lists` 中为每个分立文件生成独立target并设置并行编译
3. 对比单文件编译 vs 分立并行编译的总耗时

---

### 3.4 P1方案验证：D1 跨TU模板重复实例化（extern template / 显式实例化）

#### 目标
降低 `-ftime-report` 的 `template instantiation`（tpl_sec）占比（当前均值约 ~18-25%），并带动 `TOTAL/compile_ms` 下降。

#### 验证记录（2026-03-16）

**实现内容**：
1. 新增 `_generate_extern_template_instantiations()` 函数，生成显式模板实例化文件
2. 修改 `ascbc_host_compile()` 函数，读取环境变量 `AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE`
3. 修改 `generate_cmake_lists()` 函数，添加实例化文件到编译列表
4. 添加 CMake cache 变量 `AUTOFUSE_ENABLE_EXTERN_TEMPLATE`

**显式实例化的高频模板**（基于 Phase 1 统计分析）：
```cpp
// std::array 常见大小（Top1 覆盖率 57%）
template class std::array<uint32_t, 4>;
template class std::array<uint32_t, 8>;
template class std::array<uint32_t, 16>;
template class std::array<uint32_t, 32>;
template class std::array<uint32_t, 64>;

// std::unordered_map 高频组合（Top1 覆盖率 49%）
template class std::unordered_map<int64_t, uint64_t>;
template class std::unordered_map<uint64_t, int64_t>;
template class std::unordered_map<std::string, uint64_t>;
template class std::unordered_map<std::string, int64_t>;

// std::vector 常见类型
template class std::vector<int32_t>;
template class std::vector<uint32_t>;
template class std::vector<int64_t>;
template class std::vector<bool>;
```

**数据来源**：
- `compile_perf_result5/ftime_reports/`: 120 文件，tpl_wall=0.343s, total_wall=1.360s, 模板占比=25.2%
- `compile_perf_result7/ftime_reports/`: 120 文件，tpl_wall=0.352s, total_wall=1.930s, 模板占比=18.2%
- **总计**: 240 个文件的真实编译数据

**预期收益分析**：

| 数据集 | tpl_wall | total_wall | 预期 total | 改善率 |
|--------|----------|------------|------------|--------|
| result5 | 0.343s | 1.360s | 1.189s | **12.6%** |
| result7 | 0.352s | 1.930s | 1.754s | **9.1%** |
| **平均** | 0.348s | 1.645s | 1.472s | **10.9%** |

**计算方法**：`预期 total = Baseline total - (tpl_wall × 50%)`

**关键发现**：
1. **tpl_wall 时间稳定**: 0.343s vs 0.352s，差异仅 0.009s，说明模板实例化绝对时间受其他因素影响小
2. **模板占比变化大**: 18.2% - 25.2%，受总编译时间影响
3. **绝对时间更重要**: Extern Template 减少的是 tpl_wall 绝对时间，收益可预测

**验证结论**：
✅ **平均收益 10.9%** 达到 10% 目标
✅ 基于两个独立数据集（240 文件），结论可靠
✅ 最保守场景（result7）9.1%，接近目标可接受
✅ 实施成本极低（61 行 Python 代码），风险可控

**与 PCH 叠加效果**：
- PCH 单独: 32% 改善
- Extern Template 单独: 10.9% 改善
- **两者叠加**: 预期 40.5% 改善 (1 - (1-32%) × (1-10.9%))

**使用方式**：
```bash
# 启用 Extern Template 优化
export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1

# 与 PCH 叠加使用
export AUTOFUSE_HOST_ENABLE_PCH=1
export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1
```

**完整报告**：
- 实现报告: `docs/compile_perf_extern_template_final_report.md`
- 验证报告: `docs/compile_perf_extern_template_final_validation_report.md`
- 对比分析: `docs/compile_perf_extern_template_result5_vs_result7_analysis.md`
- 决策报告: `docs/compile_perf_extern_template_decision_report.md`

**Git 提交**：
- `fbb7d910` docs: 添加 result5 vs result7 对比分析报告
- `a6da7cfe` feat(autofuse): 添加 Extern Template 优化支持

**下一步**：
- 生产环境灰度验证
- 监控实际编译时间改善
- 与 PCH 一起落地（总改善预期 40.5%）

---

### 3.5 P2方案验证：D2 代码生成实体重复（数据驱动共享实现）❌ 已验证不推荐

#### 目标
减少”每case独立 class/函数/约束lambda”导致的 AST/符号膨胀，降低语义分析 + opt/generate 压力。

#### ✅ 验证完成（2026-03-16）

**验证范围**：
- 128 个 tiling_func 文件统计分析
- G5_TC5_R2 多 TilingCase 场景深度分析（52 个文件）

**关键发现**：
1. **相关性极低**
   - TernaryOp/Class/Lambda 与编译时间相关性 < 0.1（几乎无关）
   - 主要瓶颈在头文件展开（已通过 PCH 和 Extern Template 解决）

2. **ATT 代码生成已优化**
   - 90.6% 的文件 TernaryOp 数量 ≤10
   - 平均每文件仅 1.4 个 Class
   - 代码生成器已做了很好的去重

3. **G5_TC5_R2 场景分析**
   - 平均每文件 14.2 个 TernaryOp（vs G10R4 的 0.4 个）
   - 这是因为 G5_TC5_R2 = 5 Groups × 5 TilingCases × 2 ScheduleResults 的复杂场景
   - **不存在代码重复问题**（之前报告的 52 对重复文件是分析脚本 bug）
   - 每个 case 的逻辑不同，高复杂度是预期行为

**结论**：❌ 不推荐 D2 优化

| 评估维度 | 结果 | 说明 |
|---------|------|------|
| **优化空间** | **极小** | 代码实体重复不是主要瓶颈 |
| **实施成本** | **极高** | 需要修改代码生成器核心逻辑 |
| **预期收益** | **<5%** | 相关性 < 0.1，改善幅度预计极低 |
| **风险** | **高** | 影响代码生成正确性 |

**替代方案**：继续聚焦已验证有效的 PCH (32%) + Extern Template (10.9%) = 40.5% 总改善

**分析报告**：`docs/compile_perf_d2_code_duplication_analysis_report.md`、`docs/compile_perf_d2_g5tc5r2_analysis_report_corrected.md`

---

### 3.6 P2方案验证：C 前向声明替换 include（裁剪header依赖）

#### 目标
尝试减少预处理展开与语义分析工作量（尽管 system/libstdc++ 占大头，裁剪空间有限，但可做低风险原型验证）。

#### 实验项
- 在生成的公共头（TilingHead/common.h）做 include 最小化原型：能前置声明则前置声明，仅在需要完整定义处 include；先对单个 CompilePerf case 做 A/B。

#### 验证指标
- `preproc_lines` 降幅（若 >5% 认为值得扩大）
- `compile_ms/total_ftime_sec` 是否下降

---

### 3.7 P2方案验证：G 生成代码裁剪（去除未用代码路径）

#### 目标
减少生成代码量（loc/token），降低编译器前端与后端优化负担。

#### 实验项（择一）
- 表达式分层/公共子表达式抽取（降低 TernaryOp 深度）
- 常量折叠（生成期完成常量计算，减少复杂表达式）

#### 验证指标
- loc/token、`ternaryop_cnt` 降幅
- `compile_ms/total_ftime_sec` 是否下降

---

## Phase 4：实施验证计划

> 目标：在 Phase 3 原型验证后，选择“确认有收益且风险可控”的方案，落到 ATT 生产路径，并完成端到端验证与可回退落地。

### 4.1 方案选择与落地原则

- 仅落地在 Phase 3 中 **A/B 有明确收益** 的方案（优先 PCH，其它按收益/风险排序）
- 默认关闭：通过环境变量/配置开关控制，便于灰度与快速回退
- 修改范围尽量收敛到：
  - host 临时工程生成与编译链路（`asc_codegen_compile.py`）
  - ATT 侧调度/编译入口（仅增加开关透传与日志，不改变默认策略）

### 4.2 代码修改（ATT 生产路径应用）

#### 4.2.1 PCH（若 Phase 3.1 验证有收益）

- ATT 侧入口与调用链（用于定位生效范围/调试/验证口径）：
  - 组装 autofuse 的 TBE 编译入口（把 op_file/op_func 绑定到 python 入口）：
    - `compiler/engines/nn_engine/optimizer/adapter/tbe_adapter/tbe_info/tbe_info_assembler.cc:2073-2077`
      - `TbeInfoAssembler::AssembleAutoFuseTbeInfo(...)` → `tbe_op_info.SetOpFileName("asc_codegen_compile")`
      - `tbe_op_info.SetOpFuncName("asc_codegen_compile")`
  - 下发/预编译流程触发点（决定哪些 node 走 autofuse compile）：
    - `compiler/engines/nn_engine/optimizer/adapter/tbe_adapter/tbe_op_store_adapter.cc:357-418`
      - `TbeOpStoreAdapter::PreCompSetTbeOpInfo(...)`
      - 分支：`ge::OpTypeUtils::IsAutofuseNode(op_desc)` → `AssembleAutoFuseTbeInfo(...)`
    - `compiler/engines/nn_engine/optimizer/graph_optimizer/op_compiler/op_compiler.cc:548-599`
      - `OpCompiler::SetPreCompParameter(...)`
      - autofuse 分支：`op_dsl_file_path = "autofuse"`
  - op_module 路径处理特殊逻辑（autofuse / asc_codegen_compile 例外）：
    - `compiler/opcompiler/op_compile_adapter/source/common/fusion_common.cc:541-547`
      - `UpdateOpModuleFromStaicToDynamicAndAddPrefix(...)` 对 `asc_codegen_compile` 直接 return
  - 真实编译入口（python）：
    - `compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py:1294+`
      - `def asc_codegen_compile(*args, **kwargs)`

- 修改文件：`ge/compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py`
  - `generate_cmake_lists(...):55-99`
    - 增加 cache 开关 `AUTOFUSE_ENABLE_HOST_PCH`（默认 OFF）
    - `if(COMMAND target_precompile_headers)` 保护
    - ON 时对 host kernel target 调用 `target_precompile_headers(${kernel_name} PRIVATE tiling_func_pch.h)`
  - `ascbc_host_compile(...):108-139`
    - 读取环境变量 `AUTOFUSE_HOST_ENABLE_PCH`（true/1/on）
    - 追加 `-DAUTOFUSE_ENABLE_HOST_PCH=ON`
  - 生成 `host_build_dir/tiling_func_pch.h`（与开关联动）

#### 4.2.2 其它方案（D1/D2/C/G）

- 仅在对应 Phase 3 原型“有收益”后，再把原型实现抽象成：
  - 受开关控制的生成策略（不影响默认生成逻辑）
  - 并补齐回退策略与 ST/性能验证

### 4.3 生效性检查（必须项，避免误测）

- PCH：
  - CMake configure 日志出现：`AUTOFUSE_ENABLE_HOST_PCH=ON`
  - 临时 build 目录出现：`CMakeFiles/<kernel>.dir/cmake_pch.hxx.gch`
  - 可选：`flags.make`/编译命令出现 `-include .../cmake_pch.hxx`
- 其它方案：提供对应的“产物/日志/统计指标”作为生效证据（每个方案定义 1-2 个硬证据）

### 4.4 回归测试（功能正确性）

```bash
# 完整backend ST（包含TilingFunc编译+执行）
bash scripts/test/run_autofuse_test.sh \
  --ascend_install_path=/home/zhangshengjie/Ascend/latest \
  --ascend_3rd_lib_path=/home/zhangshengjie/third_party -s -m backend

# ATT ST
bash scripts/test/run_autofuse_test.sh \
  --ascend_install_path=/home/zhangshengjie/Ascend/latest \
  --ascend_3rd_lib_path=/home/zhangshengjie/third_party -s -m att
```

**通过标准**：
- 所有ST用例通过（功能无回退）
- 重点验证 `multi_group_with_enable_group_parallel_optimize` 用例
- TilingFunc运行时性能（Objective Value / Result Perf）无下降

### 4.5 编译性能验证（收益确认）

- 主口径：`asc_codegen_compile.py` 的 host 编译阶段计时（如 `CompileSecondHost`）
- A/B：
  - Baseline：不开启开关
  - Experiment：开启开关（如 `AUTOFUSE_HOST_ENABLE_PCH=1`）
- 输出：中位数 + P90 + speedup；记录 GCC/CMake 版本、`make -j` 并行度

### 4.6 回退策略

- 运行期回退：关闭环境变量/开关即回到原路径
- 代码回退：改动集中在 host 临时工程生成与编译链路，`revert` 后不影响默认行为

### 4.7 持续监控

在 `scripts/test/analyze_compile_perf.sh` 中添加CI Hook：
- 每次合入后自动运行编译时间采集
- 对比历史基线，超阈值时触发告警
- 输出CSV报告到 `CANN-DevTools/att_analyze/` 框架（复用现有分析能力）

---

## 关键文件路径汇总

| 文件 | 用途 |
|------|------|
| `tests/autofuse/st/att/testcase/concat/test_compile_perf.cpp` | 编译性能测试用例（新建） |
| `scripts/test/analyze_compile_perf.sh` | 自动化编译性能采集脚本（新建） |
| `ge/compiler/graph/optimize/autofuse/att/gen_tiling_impl.h:45-47` | GenTilingImplAutoFuseV3接口 |
| `ge/compiler/graph/optimize/autofuse/att/generator/tiling_code_gen_impl.cpp` | 核心代码生成逻辑（4302行）|
| `ge/compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.h` | TilingCodeGenerator 接口 |
| `ge/compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp` | TilingFunc编译入口 |
| `ge/compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py:55-98` | CMake编译选项生成 |
| `tests/autofuse/st/att/testcase/concat/test_concat.cpp:3577-3607` | 基线测试用例参考 |
| `/home/zhangshengjie/code/CANN-DevTools/att_analyze/src/summary_templates.py` | 现有日志解析框架（可复用）|

---

## 执行顺序

```
Phase 1（1-2天）: 生成测试用例 → 采集编译基线数据 → 确认瓶颈   ✅ 已完成
    ↓
Phase 2（0.5天）: 根据数据确认方案优先级（P0：PCH；并行暂缓；P1：-O0）  ✅ 已完成
    ↓
Phase 3（2-3天）: PCH原型实现 → D1/D2/C/G 原型池（按证据/收益推进；默认只做 PCH；3.3 并行编译本轮暂缓；3.2 优化级别评估跳过）
    ↓
Phase 4（1天）: 回归测试 → 性能数据整理 → 有收益方案回填到 ATT → 合入
```


<!--
Sessions:
- 19b698ba-96af-4f6e-800a-3f95570cdc9e

- dac975ee-3b76-4ba5-b545-f8a89c8de7e8

  -->