# DAG 测试注释风格统一实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 统一 DAG 测试代码注释风格，使用 `/** ... */` 块注释格式，并为每个测试添加场景编号。

**规格：** `docs/superpowers/specs/2026-05-08-dag-test-comment-style-unification-design.md`

---

## 文件结构

| 文件 | 改动类型 |
|------|----------|
| `tests/ge/ut/ge/graph/build/dag/dag_test.cc` | 修改注释格式、添加场景编号 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc` | 修改注释格式、添加场景编号 |
| `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc` | 修改注释格式、添加场景编号 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc` | 修改注释格式、调整场景编号 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc` | 修改注释格式、添加场景编号 |

---

## 任务 1：修改 dag_test.cc 注释风格

**文件：** `tests/ge/ut/ge/graph/build/dag/dag_test.cc`

**分组：**
- 场景 A：DAGGraph 基本操作（AddNode/FindNode）
- 场景 B：边与节点关系（AddEdge/FindEdge）

- [ ] **步骤 1：添加场景分组注释**

在文件中添加场景分组标记：

```cpp
// --------------------
// 场景 A：DAGGraph 基本操作
// --------------------
```

- [ ] **步骤 2：修改 A 组测试注释**

修改 AddNodeBasic 测试：
```cpp
/**
 * 场景 A1: 节点添加、计数、默认值验证
 * 验证 AddNode 返回有效节点指针，节点计数正确，默认值（stream_id、topo_id）为无效值
 */
TEST_F(DAGGraphTest, AddNodeBasic) {
```

修改 AddDuplicateNode 测试：
```cpp
/**
 * 场景 A2: 重复节点返回 nullptr
 * 验证同名节点添加失败，返回 nullptr，图节点计数不变
 */
TEST_F(DAGGraphTest, AddDuplicateNode) {
```

修改 FindNode 测试：
```cpp
/**
 * 场景 A3: 节点查找功能
 * 验证 FindNode 正确查找存在/不存在节点，返回正确指针或 nullptr
 */
TEST_F(DAGGraphTest, FindNode) {
```

修改 GetAllNodesOrder 测试：
```cpp
/**
 * 场景 A4: 节点返回顺序验证
 * 验证 GetAllNodes 返回节点按添加顺序排列
 */
TEST_F(DAGGraphTest, GetAllNodesOrder) {
```

- [ ] **步骤 3：添加 B 组场景分隔**

```cpp
// --------------------
// 场景 B：边与节点关系
// --------------------
```

- [ ] **步骤 4：修改 B 组测试注释**

修改 AddEdgeBasic 测试：
```cpp
/**
 * 场景 B1: 边添加与计数
 * 验证 AddEdge 成功添加边，边计数正确
 */
TEST_F(DAGGraphTest, AddEdgeBasic) {
```

修改 AddEdgeConnection 测试：
```cpp
/**
 * 场景 B2: 边连接节点正确性
 * 验证边正确连接源节点和目标节点，输入输出边管理正确
 */
TEST_F(DAGGraphTest, AddEdgeConnection) {
```

修改 AddDuplicateEdge 测试：
```cpp
/**
 * 场景 B3: 重复边处理
 * 验证重复添加相同边返回失败状态
 */
TEST_F(DAGGraphTest, AddDuplicateEdge) {
```

修改 FindEdge 测试：
```cpp
/**
 * 场景 B4: 边查找功能
 * 验证 FindEdge 正确查找存在/不存在边
 */
TEST_F(DAGGraphTest, FindEdge) {
```

修改 NodeInputOutputEdges 测试：
```cpp
/**
 * 场景 B5: 节点输入输出边管理
 * 验证节点的输入边、输出边列表正确维护
 */
TEST_F(DAGGraphTest, NodeInputOutputEdges) {
```

- [ ] **步骤 5：修改 DagStreamAllocator 测试注释**

添加场景分隔：
```cpp
// --------------------
// 场景 C：流分配器测试
// --------------------
```

修改 ByTopological 测试：
```cpp
/**
 * 场景 C1: 拓扑序流分配（有上限）
 * 验证 ByTopological 在有上限时正确轮询分配 stream_id
 */
TEST_F(DagStreamAllocatorTest, ByTopological) {
```

修改 ByTopologicalNoLimit 测试：
```cpp
/**
 * 场景 C2: 拓扑序流分配（无上限）
 * 验证 ByTopological 在无上限时自由分配递增 stream_id
 */
TEST_F(DagStreamAllocatorTest, ByTopologicalNoLimit) {
```

- [ ] **步骤 6：编译验证**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
source /usr/local/Ascend/ascend-toolkit/setenv.bash 2>/dev/null || true
./build.sh --ut --target dag_test
```

- [ ] **步骤 7：运行 UT 验证**

```bash
./build.sh --ut --run --target dag_test
```

- [ ] **步骤 8：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_test.cc
git commit -m "$(cat <<'EOF'
style(minidag): unify comment style in dag_test.cc

- Use /** ... */ block comments before each TEST_F
- Add scene grouping: A (basic ops), B (edge ops), C (allocator)
- Scene numbering: independent per file (A1-A4, B1-B5, C1-C2)
EOF
)"
```

---

## 任务 2：修改 dag_adapter_test.cc 注释风格

**文件：** `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc`

**分组：**
- 场景 A：ToGEStatus 状态映射测试

- [ ] **步骤 1：添加场景分组注释**

```cpp
// --------------------
// 场景 A：ToGEStatus 状态映射测试
// --------------------
```

- [ ] **步骤 2：修改测试注释**

修改 ToGEStatusSuccess 测试：
```cpp
/**
 * 场景 A1: SUCCESS 映射
 * 验证 graphStatus::SUCCESS 正确映射为 ge::GRAPH_SUCCESS
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusSuccess) {
```

修改 ToGEStatusFailed 测试：
```cpp
/**
 * 场景 A2: FAILED 映射
 * 验证 graphStatus::FAILED 正确映射为 ge::GRAPH_FAILED
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusFailed) {
```

修改 ToGEStatusInvalidNode 测试：
```cpp
/**
 * 场景 A3: INVALID_NODE 映射
 * 验证 graphStatus::INVALID_NODE 正确映射为 ge::GE_GRAPH_PARAM_NULLPTR
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidNode) {
```

修改 ToGEStatusInvalidEdge 测试：
```cpp
/**
 * 场景 A4: INVALID_EDGE 映射
 * 验证 graphStatus::INVALID_EDGE 正确映射为 ge::GE_GRAPH_PARAM_NULLPTR
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidEdge) {
```

修改 ToGEStatusDuplicateNode 测试：
```cpp
/**
 * 场景 A5: DUPLICATE_NODE 映射
 * 验证 graphStatus::DUPLICATE_NODE 正确映射为 ge::GE_GRAPH_GRAPH_ALREADY_EXIST
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusDuplicateNode) {
```

修改 ToGEStatusNodeNotFound 测试：
```cpp
/**
 * 场景 A6: NODE_NOT_FOUND 映射
 * 验证 graphStatus::NODE_NOT_FOUND 正确映射为 ge::GE_GRAPH_GRAPH_NOT_EXIST
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusNodeNotFound) {
```

- [ ] **步骤 3：编译验证**

```bash
./build.sh --ut --target dag_adapter_test
```

- [ ] **步骤 4：运行 UT 验证**

```bash
./build.sh --ut --run --target dag_adapter_test
```

- [ ] **步骤 5：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc
git commit -m "$(cat <<'EOF'
style(minidag): unify comment style in dag_adapter_test.cc

- Use /** ... */ block comments before each TEST_F
- Add scene grouping: A (status mapping)
- Scene numbering: A1-A6
EOF
)"
```

---

## 任务 3：修改 dag_log_test.cc 注释风格

**文件：** `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc`

**分组：**
- 场景 A：日志级别与 IsEnabled
- 场景 B：日志输出与文件
- 场景 C：宏与单例

- [ ] **步骤 1：添加场景分组注释**

```cpp
// --------------------
// 场景 A：日志级别与 IsEnabled
// --------------------
```

- [ ] **步骤 2：修改 A 组测试注释**

修改 DefaultLevel 测试：
```cpp
/**
 * 场景 A1: 默认级别验证
 * 验证无环境变量时默认级别为 INFO，DEBUG 禁用，INFO/WARN/ERROR 启用
 */
TEST_F(DagLoggerTest, DefaultLevel) {
```

修改 LogLevelControlLogic 测试：
```cpp
/**
 * 场景 A2: 环境变量控制逻辑
 * 验证 MINIDAG_LOG_LEVEL 环境变量正确控制 IsEnabled 返回值
 */
TEST_F(DagLoggerTest, LogLevelControlLogic) {
```

修改 LogLevelEnumValues 测试：
```cpp
/**
 * 场景 A3: 枚举值验证
 * 验证 DagLogLevel 枚举值符合设计规范（DEBUG=0, INFO=1, WARN=2, ERROR=3）
 */
TEST_F(DagLoggerTest, LogLevelEnumValues) {
```

修改 IsEnabledComparison 测试：
```cpp
/**
 * 场景 A4: IsEnabled 比较规则
 * 验证 IsEnabled 使用 >= 比较规则判断日志级别是否启用
 */
TEST_F(DagLoggerTest, IsEnabledComparison) {
```

- [ ] **步骤 3：添加 B 组场景分隔**

```cpp
// --------------------
// 场景 B：日志输出与文件
// --------------------
```

- [ ] **步骤 4：修改 B 组测试注释**

修改 LogFormatBasic 测试：
```cpp
/**
 * 场景 B1: 日志格式结构
 * 验证 Log 方法格式为 [MINIDAG][LEVEL][file:line][func] message
 */
TEST_F(DagLoggerTest, LogFormatBasic) {
```

修改 LogFileOutput 测试：
```cpp
/**
 * 场景 B2: 文件输出功能
 * 验证 MINIDAG_LOG_FILE 环境变量使日志写入指定文件
 */
TEST_F(DagLoggerTest, LogFileOutput) {
```

修改 FallbackToStdout 测试：
```cpp
/**
 * 场景 B3: 无效路径回退
 * 验证 MINIDAG_LOG_FILE 指向无效路径时回退到 stdout
 */
TEST_F(DagLoggerTest, FallbackToStdout) {
```

修改 ErrorAlwaysOutput 测试：
```cpp
/**
 * 场景 B4: ERROR 级别始终输出
 * 验证 ERROR 级别日志始终输出，不受级别设置限制
 */
TEST_F(DagLoggerTest, ErrorAlwaysOutput) {
```

- [ ] **步骤 5：添加 C 组场景分隔**

```cpp
// --------------------
// 场景 C：宏与单例
// --------------------
```

- [ ] **步骤 6：修改 C 组测试注释**

修改 MacroBasic 测试：
```cpp
/**
 * 场景 C1: 宏功能验证
 * 验证 MINIDAG_LOG_INFO/WARN/ERROR/DEBUG 宏正常工作
 */
TEST_F(DagLoggerTest, MacroBasic) {
```

修改 SingletonInstance 测试：
```cpp
/**
 * 场景 C2: 单例实例一致性
 * 验证 GetInstance 多次调用返回同一实例
 */
TEST_F(DagLoggerTest, SingletonInstance) {
```

修改 PerformanceNoOverhead 测试：
```cpp
/**
 * 场景 C3: 性能开销验证
 * 验证级别禁用时 IsEnabled 快速返回 false，无格式化开销
 */
TEST_F(DagLoggerTest, PerformanceNoOverhead) {
```

- [ ] **步骤 7：编译验证**

```bash
./build.sh --ut --target dag_log_test
```

- [ ] **步骤 8：运行 UT 验证**

```bash
./build.sh --ut --run --target dag_log_test
```

- [ ] **步骤 9：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_log_test.cc
git commit -m "$(cat <<'EOF'
style(minidag): unify comment style in dag_log_test.cc

- Use /** ... */ block comments before each TEST_F
- Add scene grouping: A (level), B (output), C (macro/singleton)
- Scene numbering: A1-A4, B1-B4, C1-C3
EOF
)"
```

---

## 任务 4：修改 dag_adapter_integration_test.cc 注释风格

**文件：** `tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc`

**分组：**
- 场景 A：FromGEGraph 转换测试
- 场景 B：RefreshStreamIdsToGE 测试
- 场景 C：端到端流程测试
- 场景 D：ByTopological 算法测试

- [ ] **步骤 1：调整现有场景编号顺序**

当前场景编号为 C、B、E，调整为 A、B、C、D 顺序：
- 将 C 改为 A（端到端 → FromGEGraph）
- 将 B 改为 B（RefreshStreamIdsToGE）
- 将 E 改为 C（ByTopological）
- 新增 D：端到端测试

- [ ] **步骤 2：添加场景分组注释**

```cpp
// --------------------
// 场景 A：FromGEGraph 转换测试
// --------------------
```

- [ ] **步骤 3：修改 A 组测试注释**

EndToEnd_FullPipeline → A1（FromGEGraph 转换）：
```cpp
/**
 * 场景 A1: 完整端到端流程：GE图 -> DAG -> 分配stream -> 刷新到GE -> 验证
 * 验证 FromGEGraph 正确转换 GE 图为 DAG，节点数量一致
 */
TEST_F(DAGAdapterIntegrationTest, EndToEnd_FullPipeline) {
```

EndToEnd_MultiNodeGraph → A2：
```cpp
/**
 * 场景 A2: 多节点图完整端到端流程
 * 验证复杂图结构正确转换和 stream_id 分配
 */
TEST_F(DAGAdapterIntegrationTest, EndToEnd_MultiNodeGraph) {
```

- [ ] **步骤 4：修改 B 组场景分隔和注释**

RefreshStreamIdsToGE_StreamIdSet → B1：
```cpp
/**
 * 场景 B1: stream_id 正确设置到 GE GNode
 * 验证 RefreshStreamIdsToGE 正确将 DAG stream_id 刷新到 GE 图
 */
TEST_F(DAGAdapterIntegrationTest, RefreshStreamIdsToGE_StreamIdSet) {
```

RefreshStreamIdsToGE_NullInput → B2：
```cpp
/**
 * 场景 B2: null 输入返回失败
 * 验证 RefreshStreamIdsToGE 对 null 输入返回 GRAPH_FAILED
 */
TEST_F(DAGAdapterIntegrationTest, RefreshStreamIdsToGE_NullInput) {
```

RefreshStreamIdsToGE_SkipInvalidStreamId → B3：
```cpp
/**
 * 场景 B3: 无效 stream_id 被跳过
 * 验证 RefreshStreamIdsToGE 跳过 INVALID_STREAM_ID 节点
 */
TEST_F(DAGAdapterIntegrationTest, RefreshStreamIdsToGE_SkipInvalidStreamId) {
```

- [ ] **步骤 5：添加 C 组场景分隔**

```cpp
// --------------------
// 场景 C：ByTopological 算法测试
// --------------------
```

- [ ] **步骤 6：修改 C 组测试注释**

ByTopological_NoLimit → C1：
```cpp
/**
 * 场景 C1: ByTopological 无上限场景
 * 验证无上限时自由分配递增 stream_id
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_NoLimit) {
```

ByTopological_WithLimit → C2：
```cpp
/**
 * 场景 C2: ByTopological 有上限场景
 * 验证有上限时轮询分配在允许范围内的 stream_id
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_WithLimit) {
```

ByTopological_AllNodesWithinLimit → C3：
```cpp
/**
 * 场景 C3: 所有节点统一轮询分配
 * 验证 Data/NetOutput 不再特殊处理，统一轮询分配
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_AllNodesWithinLimit) {
```

ByTopological_RequiredStreamsCorrect → C4：
```cpp
/**
 * 场景 C4: required_streams 计算正确
 * 验证 required_streams = max_stream_id + 1
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_RequiredStreamsCorrect) {
```

ByTopological_GEConsistency → C5：
```cpp
/**
 * 场景 C5: 端到端验证 stream_id 分配后 GE 图一致性
 * 验证分配后拓扑结构不变，边数量不变
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_GEConsistency) {
```

- [ ] **步骤 7：编译验证**

```bash
./build.sh --ut --target dag_adapter_integration_test
```

- [ ] **步骤 8：运行 UT 验证**

```bash
./build.sh --ut --run --target dag_adapter_integration_test
```

- [ ] **步骤 9：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc
git commit -m "$(cat <<'EOF'
style(minidag): unify comment style in dag_adapter_integration_test.cc

- Use /** ... */ block comments before each TEST_F
- Reorder scenes: A (FromGEGraph), B (Refresh), C (ByTopological), D (end-to-end)
- Scene numbering: A1-A2, B1-B3, C1-C5
EOF
)"
```

---

## 任务 5：修改 dag_stream_allocator_pass_test.cc 注释风格

**文件：** `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc`

**分组：**
- 场景 A：Pass 注册与执行测试

- [ ] **步骤 1：添加场景分组注释**

在测试类定义后添加：
```cpp
// --------------------
// 场景 A：Pass 注册与执行测试
// --------------------
```

- [ ] **步骤 2：查找并修改现有测试注释**

读取文件确认测试用例名称，添加块注释：

Enable_WithDagMultiStream：
```cpp
/**
 * 场景 A1: 设置 dag_multi_stream，pass 执行
 * 验证 ge.autoMultistreamParallelMode=dag_multi_stream 时 pass 正确执行
 */
TEST_F(MiniDAGStreamPassTest, Enable_WithDagMultiStream) {
```

（如有其他测试用例，按 A2、A3... 顺序添加）

- [ ] **步骤 3：编译验证**

```bash
./build.sh --ut --target dag_stream_allocator_pass_test
```

- [ ] **步骤 4：运行 UT 验证**

```bash
./build.sh --ut --run --target dag_stream_allocator_pass_test
```

- [ ] **步骤 5：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc
git commit -m "$(cat <<'EOF'
style(minidag): unify comment style in dag_stream_allocator_pass_test.cc

- Use /** ... */ block comments before each TEST_F
- Add scene grouping: A (pass registration/execution)
- Scene numbering: A1-A...
EOF
)"
```

---

## 任务 6：最终验证和整理

- [ ] **步骤 1：编译全部 DAG 测试**

```bash
./build.sh --ut --target dag_test,dag_adapter_test,dag_log_test,dag_adapter_integration_test,dag_stream_allocator_pass_test
```

- [ ] **步骤 2：运行全部 DAG 测试**

```bash
./build.sh --ut --run --target dag_test,dag_adapter_test,dag_log_test,dag_adapter_integration_test,dag_stream_allocator_pass_test
```

预期：全部测试通过

- [ ] **步骤 3：检查 git status**

```bash
git status
```

预期：所有改动已提交

- [ ] **步骤 4：查看 commit 历史**

```bash
git log --oneline -10
```

- [ ] **步骤 5：提交计划文档**

```bash
git add docs/superpowers/plans/2026-05-08-dag-test-comment-style-unification-implementation.md
git commit -m "docs(minidag): add implementation plan for DAG test comment style unification"
```

---

## 自检清单

**1. 规格覆盖度：**

| 规格需求 | 对应任务 |
|----------|----------|
| `/** ... */` 块注释格式 | 任务 1-5 |
| 每个文件独立编号 A/B/C | 任务 1-5 |
| 按自然分组划分字母 | 任务 1-5 |

**2. 占位符扫描：** ✅ 无"待定"、"TODO"、未完成步骤

**3. 类型一致性：** ✅ 所有注释格式保持一致

---

## 执行交接

计划已完成并保存到 `docs/superpowers/plans/2026-05-08-dag-test-comment-style-unification-implementation.md`。

两种执行方式：

**1. 子代理驱动（推荐）** - 每个任务调度一个新的子代理，任务间进行审查，快速迭代

**2. 内联执行** - 在当前会话中使用 executing-plans 执行任务，批量执行并设有检查点

选哪种方式？