# DAG 测试代码注释风格统一规范

## 背景

DAG 相关测试文件（`tests/ge/ut/ge/graph/build/dag/`）的注释风格需要与项目其他测试文件保持一致。

## 目标

统一 DAG 测试代码的注释风格：
1. 函数开头的注释使用 `/** ... */` 块注释格式
2. 场景编号每个文件独立编号 A/B/C

## 规范详情

### 1. 注释格式

每个测试函数使用 `/** ... */` 块注释，格式如下：

```cpp
/**
 * 场景 A1: 测试标题
 * 测试详细描述（可选，说明测试目的、验证内容等）
 */
TEST_F(TestClassName, TestFunctionName) {
  // ...
}
```

**规则：**
- 注释必须放在 `TEST_F` 或 `TEST` 定义之前
- 场景编号格式：`场景 XN:` 其中 X 是字母（A/B/C/D...），N 是数字
- 标题应简短描述测试核心内容
- 详细描述可选，用于补充说明复杂测试场景

### 2. 场景编号规则

**独立性：**
- 每个文件独立编号，所有文件都从 A 开始
- 不同文件之间不共享字母编号

**分组依据：**
- 参考现有测试文件的结构
- 查看文件中已有的测试类型分布
- 按自然分组划分字母（同类测试归为一组）

**编号格式：**
- 组字母：A, B, C, D...（按分组顺序）
- 组内编号：1, 2, 3...（按测试顺序）
- 组合格式：A1, A2, A3... B1, B2... C1, C2...

### 3. 各文件分组建议

#### dag_test.cc
- **场景 A：DAGGraph 基本操作**
  - A1: AddNodeBasic - 节点添加、计数、默认值验证
  - A2: AddDuplicateNode - 重复节点返回 nullptr
  - A3: FindNode - 节点查找功能
  - A4: GetAllNodesOrder - 节点返回顺序验证
- **场景 B：边与节点关系**
  - B1: AddEdgeBasic - 边添加与计数
  - B2: AddEdgeConnection - 边连接节点正确性
  - B3: AddDuplicateEdge - 重复边处理
  - B4: FindEdge - 边查找功能
  - B5: NodeInputOutputEdges - 节点输入输出边管理

#### dag_adapter_test.cc
- **场景 A：ToGEStatus 状态映射**
  - A1: ToGEStatusSuccess - SUCCESS 映射
  - A2: ToGEStatusFailed - FAILED 映射
  - A3: ToGEStatusInvalidNode - INVALID_NODE 映射
  - A4: ToGEStatusInvalidEdge - INVALID_EDGE 映射
  - A5: ToGEStatusDuplicateNode - DUPLICATE_NODE 映射
  - A6: ToGEStatusNodeNotFound - NODE_NOT_FOUND 映射

#### dag_log_test.cc
- **场景 A：日志级别与 IsEnabled**
  - A1: DefaultLevel - 默认级别验证
  - A2: LogLevelControlLogic - 环境变量控制逻辑
  - A3: LogLevelEnumValues - 枚举值验证
  - A4: IsEnabledComparison - IsEnabled 比较规则
- **场景 B：日志输出与文件**
  - B1: LogFormatBasic - 日志格式结构
  - B2: LogFileOutput - 文件输出功能
  - B3: FallbackToStdout - 无效路径回退
  - B4: ErrorAlwaysOutput - ERROR 级别始终输出
- **场景 C：宏与单例**
  - C1: MacroBasic - 宏功能验证
  - C2: SingletonInstance - 单例实例一致性
  - C3: PerformanceNoOverhead - 性能开销验证

#### dag_adapter_integration_test.cc
- **场景 A：FromGEGraph 转换**
  - A1: FromGEGraph_Success - 正常转换成功
  - A2: FromGEGraph_NullInput - 空输入处理
- **场景 B：RefreshStreamIdsToGE**
  - B1: RefreshStreamIdsToGE_StreamIdSet - stream_id 正确设置
  - B2: RefreshStreamIdsToGE_NullInput - null 输入返回失败
  - B3: RefreshStreamIdsToGE_SkipInvalidStreamId - 无效 stream_id 被跳过
- **场景 C：端到端流程**
  - C1: EndToEnd_FullPipeline - 完整端到端流程
  - C2: EndToEnd_MultiNodeGraph - 多节点图完整流程
- **场景 D：ByTopological 算法**
  - D1: ByTopological_NoLimit - 无上限场景
  - D2: ByTopological_WithLimit - 有上限场景
  - D3: ByTopological_AllNodesWithinLimit - 统一轮询分配
  - D4: ByTopological_RequiredStreamsCorrect - required_streams 计算
  - D5: ByTopological_GEConsistency - GE 图一致性验证

#### dag_stream_allocator_pass_test.cc
- **场景 A：Pass 注册与执行**
  - A1: PassRegisteredCorrectly - Pass 正确注册
  - A2: PassExecutedWhenEnabled - 启用时执行
  - A3: PassSkippedWhenDisabled - 禁用时跳过

## 实现要求

### 修改范围
- `tests/ge/ut/ge/graph/build/dag/dag_test.cc`
- `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc`
- `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc`
- `tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc`
- `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc`

### 不修改的内容
- 测试逻辑本身
- 测试函数名称
- 文件头部版权声明

### 验证标准
- 所有测试函数上方均有 `/** ... */` 块注释
- 注释格式符合规范
- 场景编号正确（字母分组、数字编号）
- 编译通过，测试运行无变化