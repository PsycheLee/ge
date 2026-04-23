# MiniDAG 日志系统设计

**日期**: 2026-04-22
**版本**: v1.0
**状态**: 待审查

---

# 简介

## 目的

本文档描述 MiniDAG 模块的日志系统设计，为开发人员提供实现规范。MiniDAG 是 GE 图引擎中用于流分配算法验证的独立 DAG 数据结构模块。

## 范围

本文档包括：
- MiniDAG 核心层独立日志系统的设计
- Adapter 层日志集成方案
- 日志接口定义、使用规范和编译配置

本文档不包括：
- 日志系统的性能优化细节
- 日志格式的高级定制功能

---

# 总体概述

## 软件概述

### 项目介绍

MiniDAG 是 GE 流分配优化项目的一部分，核心层设计为无 GE 依赖的纯 DAG 数据结构。日志系统用于生产运行场景，帮助追踪流分配算法的执行过程和问题诊断。

### 产品环境介绍

MiniDAG 位于 GE 编译流程的流分配阶段：
- **核心层**：`compiler/graph/build/dag/`，无 GE 依赖，编译到 `libge_compiler.so`
- **Adapter层**：`compiler/graph/build/stream/dag_adapter.h/cc`，依赖 GE，连接 GE 日志系统

## 软件功能

日志系统提供以下功能：
1. 核心层独立日志输出（DEBUG/INFO/WARN/ERROR 四级）
2. 环境变量控制日志级别（`MINIDAG_LOG_LEVEL`）
3. 环境变量控制日志输出位置（`MINIDAG_LOG_FILE`）
4. Adapter 层集成 GE 日志系统

## 设计约束

1. **核心层不能依赖 GE**：不能引入 `ge_log.h` 或 `dlog_pub.h`
2. **独立日志系统**：核心层必须实现独立的日志机制
3. **最小化实现**：仅满足生产运行需求，不做过度设计

## 假设和依赖关系

- 依赖标准 C 库（`stdio.h`、`stdarg.h`）
- Adapter 层依赖 GE 日志系统（`framework/common/debug/ge_log.h`）

---

# 日志系统设计

## 整体架构

```
┌─────────────────────────────────────────────────────────┐
│                   Adapter层 (依赖GE)                     │
│  dag_adapter.cc                                        │
│  使用 GE 的 ge_log：GELOGD/GELOGI/GELOGW/GE_LOGE                        │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    核心层 (无GE依赖)                     │
│  dag_graph.cc / dag_stream_allocator.cc                 │
│  使用 minidag 独立日志：MINIDAG_LOG_DEBUG/INFO/WARN/ERROR               │
│                                                         │
│  ┌───────────────────────────────────────────────────┐ │
│  │  dag_log.h / dag_log.cc                            │ │
│  │  DagLogger 单例类                                   │ │
│  │  环境变量：MINIDAG_LOG_LEVEL / MINIDAG_LOG_FILE    │ │
│  └───────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

**设计要点**：
- 核心层新增 `dag_log.h/cc`，实现独立日志系统
- Adapter 层引入 GE 头文件，使用现有 GE 日志宏
- 两层日志独立，输出位置可能不同

## 功能需求

### 核心层日志功能

1. **日志级别控制**
   - 环境变量：`MINIDAG_LOG_LEVEL`
   - 取值：0=DEBUG, 1=INFO, 2=WARN, 3=ERROR
   - 默认值：INFO (1)
   - 解析时机：单例创建时自动读取

2. **日志输出位置**
   - 环境变量：`MINIDAG_LOG_FILE`
   - 默认行为：输出到 stdout（打屏）
   - 指定路径：输出到指定文件（追加模式）
   - 文件打开失败：fallback 到 stdout

3. **日志格式**
   ```
   [MINIDAG][LEVEL][file:line][function] message
   ```
   示例：
   ```
   [MINIDAG][INFO][dag_stream_allocator.cc:15][ByTopological] ByTopological start: graph=test, nodes=10
   ```

4. **初始化方式**
   - 饿汉式单例：静态初始化阶段自动完成
   - 无需手动调用 `Init()`

### Adapter层日志功能

使用 GE 日志宏：
- `GELOGD` - DEBUG 级别
- `GELOGI` - INFO 级别
- `GELOGW` - WARN 级别
- `GE_LOGE` - ERROR 级别

## 非功能需求

### 可维护性

- 日志宏设计简洁，一行代码完成日志输出
- 日志级别判断在宏内部完成，调用方无需关心

### 可测试性

- 日志系统可独立测试
- 测试时可通过环境变量控制输出

### 性能

- 日志级别判断在宏内部完成，不满足级别时无额外开销
- DEBUG 级别日志在生产环境默认关闭，无性能影响

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 不适用 | 日志系统不影响编译优化流程 |
| 动态 Shape | 不适用 | 日志系统独立于 shape 处理 |
| 动态 Shape 静态子图 | 不适用 | 日志系统不影响图拆分边界 |
| 离线场景 | 不适用 | 日志系统不影响 atc 编译流程或 OM 产物 |
| 在线场景 | 不适用 | 日志系统不影响框架适配 |

---

# 接口设计

## 新增接口描述

### dag_log.h

```cpp
namespace minidag {

// 日志级别枚举
enum class DagLogLevel {
  DEBUG = 0,
  INFO = 1,
  WARN = 2,
  ERROR = 3
};

// 日志管理类（饿汉式单例）
class DagLogger {
 public:
  static DagLogger& GetInstance();

  // 日志输出
  void Log(DagLogLevel level, const char* file, int line,
           const char* func, const char* fmt, ...);

  // 级别判断
  bool IsEnabled(DagLogLevel level) const;

 private:
  DagLogger();  // 构造时自动初始化
  ~DagLogger();

  DagLogLevel level_ = DagLogLevel::INFO;
  FILE* output_ = nullptr;
  bool is_file_ = false;

  void ReadLogLevelFromEnv();
  void ReadLogFileFromEnv();
};

}  // namespace minidag

// 日志宏定义
#define MINIDAG_LOG_DEBUG(fmt, ...)                                           \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::DEBUG)) {                      \
      logger.Log(minidag::DagLogLevel::DEBUG, __FILE__, __LINE__,             \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

#define MINIDAG_LOG_INFO(fmt, ...)                                            \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::INFO)) {                       \
      logger.Log(minidag::DagLogLevel::INFO, __FILE__, __LINE__,              \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

#define MINIDAG_LOG_WARN(fmt, ...)                                            \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::WARN)) {                       \
      logger.Log(minidag::DagLogLevel::WARN, __FILE__, __LINE__,              \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

#define MINIDAG_LOG_ERROR(fmt, ...)                                           \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    logger.Log(minidag::DagLogLevel::ERROR, __FILE__, __LINE__,               \
               __FUNCTION__, fmt, ##__VA_ARGS__);                             \
  } while (0)
```

## 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 不涉及 - 内部模块接口 |
| 接口说明 | 是否需要补充资料说明 | 不涉及 |
| 接口说明 | 接口文档中是否明确接口原型 | 是 |
| 接口兼容 | 接口行为兼容性 | 不涉及 - 新增接口 |
| 接口兼容 | 新接口在老版本上是否能正常工作 | 不涉及 - 新增接口 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 不涉及 |

---

# 软件设计

## 关键数据结构

### DagLogger 类

| 成员 | 类型 | 说明 |
|------|------|------|
| `level_` | `DagLogLevel` | 当前日志级别，默认 INFO |
| `output_` | `FILE*` | 输出文件指针（stdout 或文件） |
| `is_file_` | `bool` | 是否输出到文件 |

## 关键技术/算法

### 饿汉式单例

```cpp
DagLogger& DagLogger::GetInstance() {
  static DagLogger instance;  // 静态初始化，线程安全
  return instance;
}

DagLogger::DagLogger() {
  ReadLogLevelFromEnv();
  ReadLogFileFromEnv();
}
```

### 环境变量解析

```cpp
void DagLogger::ReadLogLevelFromEnv() {
  const char* level_str = getenv("MINIDAG_LOG_LEVEL");
  if (level_str != nullptr) {
    int level = atoi(level_str);
    if (level >= 0 && level <= 3) {
      level_ = static_cast<DagLogLevel>(level);
    }
  }
}

void DagLogger::ReadLogFileFromEnv() {
  const char* file_path = getenv("MINIDAG_LOG_FILE");
  if (file_path != nullptr && strlen(file_path) > 0) {
    output_ = fopen(file_path, "a");
    if (output_ != nullptr) {
      is_file_ = true;
    } else {
      output_ = stdout;  // fallback
    }
  } else {
    output_ = stdout;
  }
}
```

## 流程设计

### 日志输出流程

```
调用 MINIDAG_LOG_xxx(fmt, ...)
        │
        ▼
┌─────────────────────────────────┐
│ 获取 DagLogger 单例              │
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│ IsEnabled(level) 检查           │
│ - DEBUG/INFO/WARN: 条件判断     │
│ - ERROR: 直接输出               │
└─────────────────────────────────┘
        │ (满足级别)
        ▼
┌─────────────────────────────────┐
│ Log(level, file, line, func...) │
│ - 格式化输出                     │
│ - 写入 output_ (stdout/文件)    │
│ - 如果是文件，fflush            │
└─────────────────────────────────┘
```

## 文件组织

```
compiler/graph/build/dag/
├── dag_types.h        # 已有
├── dag_node.h/cc      # 已有
├── dag_edge.h/cc      # 已有
├── dag_graph.h/cc     # 已有（添加日志）
├── dag_stream_allocator.h/cc  # 已有（添加日志）
├── dag_log.h          # 【新增】日志头文件
└── dag_log.cc         # 【新增】日志实现

compiler/graph/build/stream/
├── dag_adapter.h/cc   # 已有（添加 GE 日志）
```

## 错误处理

### 系统错误

| 错误场景 | 处理方式 |
|----------|----------|
| 环境变量值非法 | 使用默认值，不报错 |
| 日志文件打开失败 | fallback 到 stdout，不报错 |
| 日志文件写入失败 | 忽略错误，继续执行 |

### 接口错误

不涉及外部接口错误码。

---

# 安全检查

## 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | 日志文件在析构时关闭，生命周期与进程相同 | 是，但属于进程级资源，无需特殊处理 |
| 是否创建新线程 | 不创建新线程 | 不涉及 |

---

# 兼容性检查

不涉及 OM 文件或接口兼容性问题。

---

# DT设计

## 测试边界

- **测试入口**：`dag_log.h/cc` 的 API
- **测试出口**：日志输出内容验证
- **打桩模块**：环境变量模拟

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | 默认级别 INFO，输出 stdout | 设置不同环境变量，验证输出 | UT |
| 功能 | MINIDAG_LOG_LEVEL 控制级别 | 设置 0-3，验证各级别输出 | UT |
| 功能 | MINIDAG_LOG_FILE 输出到文件 | 设置路径，验证文件内容 | UT |
| 功能 | 文件打开失败 fallback | 设置无效路径，验证输出到 stdout | UT |
| 功能 | 日志宏正确输出格式 | 验证输出格式符合规范 | UT |
| 性能 | 日志级别关闭时无开销 | benchmark 测试 | UT |

## 测试框架设计

现有 gtest 框架满足测试要求。

---

# 验收标准

| 验收项 | 标准 | 验证方式 |
|--------|------|----------|
| dag_log.h/cc 创建 | 文件存在 | 文件检查 |
| CMakeLists.txt 配置 | dag_log.cc 加入编译列表 | 编译检查 |
| 编译成功 | 无编译错误 | ninja ge_compiler |
| 日志级别控制生效 | 环境变量正确控制输出 | UT 测试 |
| 日志输出位置控制生效 | stdout/文件输出正确 | UT 测试 |
| Adapter 层 GE 日志集成 | GE_LOG 宏正确使用 | ST 测试 |