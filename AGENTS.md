# AGENTS.md

本文件为 agent 在此代码仓库中工作时提供指导。

## 项目概述

GE (Graph Engine) 是华为 CANN 的图引擎 - 面向昇腾 AI 处理器的高性能图编译器和执行器。GE 提供图优化、多流并行执行、内存复用优化和模型下沉等能力。

项目支持 PyTorch、TensorFlow、ONNX 和 PB 模型格式，以两种模式运行：
- **在线模式**：GE 作为深度学习框架的后端集成（通过 TorchAir、TFA）
- **离线模式**：使用 atc (Ascend Tensor Compiler) 进行独立模型编译

## 构建命令

### 基础构建
```bash
bash build.sh                    # 构建所有组件
bash build.sh --ge_compiler      # 仅构建编译器
bash build.sh --ge_executor      # 仅构建执行器
bash build.sh --dflow            # 仅构建 dflow
bash build.sh -j16               # 16个并行线程
bash build.sh --build_type=Debug # Debug 构建
bash build_third_party.sh        # 构建第三方依赖
```

### 清理构建产物
```bash
rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/
```

## 测试命令

### 运行测试
```bash
# 运行所有测试
sh tests/run_test.sh

# 运行单元测试
sh tests/run_test.sh -u
sh tests/run_test.sh --ut

<<<<<<< Updated upstream
### GE 单元测试 / 系统测试
**使用技能**: `ge-dt-runner`
=======
# 运行系统测试
sh tests/run_test.sh -s
sh tests/run_test.sh --st
>>>>>>> Stashed changes

# 带覆盖率
sh tests/run_test.sh -u -c
sh tests/run_test.sh --ut --cov

# 指定线程数和详细输出
sh tests/run_test.sh -u -j16 -v
```
<<<<<<< Updated upstream
/skill ge-dt-runner <目标或参数>
```

**支持操作**:
- 编译特定测试目标
- 运行特定测试用例
- 处理测试相关依赖和环境配置

**示例**:
- "编译并运行测试" → 使用 `/skill ge-dt-runner`
- "运行某个特定用例" → 使用 `/skill ge-dt-runner <测试名称>`
=======

### 运行特定模块测试
```bash
sh tests/run_test.sh -u=ge           # GE 单元测试
sh tests/run_test.sh -u=ge_common    # GE 通用测试
sh tests/run_test.sh -u=rt           # 运行时测试
sh tests/run_test.sh -u=python       # Python 测试
sh tests/run_test.sh -u=parser       # 解析器测试
sh tests/run_test.sh -u=dflow        # 分布式流测试
sh tests/run_test.sh -u=engines      # 所有引擎测试
sh tests/run_test.sh -u=fe           # 融合引擎测试
sh tests/run_test.sh -u=dvpp         # DVPP 引擎测试
sh tests/run_test.sh -u=aicpu        # AICPU 引擎测试
sh tests/run_test.sh -u=ffts         # FFTS 引擎测试
sh tests/run_test.sh -u=rts          # RTS 引擎测试
sh tests/run_test.sh -u=hcce         # HCCE 引擎测试
```
>>>>>>> Stashed changes

### 编译测试
```bash
<<<<<<< Updated upstream
rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/ build_cmake_gcov/
=======
sh scripts/build_fwk.sh -t           # 编译单元测试
sh scripts/build_fwk.sh -s           # 编译系统测试
sh scripts/build_fwk.sh -u           # 编译并运行单元测试
sh scripts/build_fwk.sh -s           # 编译并运行系统测试
>>>>>>> Stashed changes
```

## 代码风格

### 命名约定
- **类名**：PascalCase（如 `ComputeGraph`, `Analyzer`）
- **公共方法**：PascalCase（如 `BuildJsonObject`, `GetName`）
- **私有方法**：camelCase（如 `tensorInfoToJson`, `saveOpInfo`）
- **变量/参数**：camelCase（如 `session_id`, `graph_id`）
- **成员变量**：camelCase + 下划线后缀（如 `json_file_name_`, `mutex_`）
- **常量**：k 前缀 + PascalCase（如 `kFileAuthority`, `kJsonDumpLevel`）
- **类型别名**：PascalCase（如 `GraphInfoPtr`, `ComputeGraphPtr`）

### 头文件包含顺序
1. 版权声明
2. 头文件保护
3. 第三方库头文件
4. 标准库头文件
5. 项目内部头文件（按字母顺序）
6. 命名空间

### 错误处理
- 使用 `GE_CHECK_NOTNULL` 宏检查空指针
- 使用 `GELOGE` 和 `REPORT_INNER_ERR_MSG` 记录错误
- 返回 `SUCCESS` 或 `FAILED` 状态码
- 使用 try-catch 处理异常

### 类型使用
- 优先使用智能指针（`std::shared_ptr`）
- 使用项目定义的类型别名（如 `GraphInfoPtr`, `ComputeGraphPtr`）
- 使用具体大小的整数类型（`uint64_t`, `int32_t`）
- 枚举使用 `enum class`

### 注释风格
- 使用 Doxygen 风格注释（`@brief`, `@param`, `@return`）
- 支持中文注释说明
- 行内注释说明常量含义

## 高层架构

### 核心组件
1. **GE 编译器** (`compiler/`)：将 AscendIR 编译为可执行模型（OM 文件）
2. **GE 执行器** (`runtime/`)：在昇腾设备上执行模型
3. **atc** (Ascend Tensor Compiler)：独立的离线编译工具

### 关键目录
| 目录 | 用途 |
|------|------|
| `api/` | 公共 API 接口 |
| `base/` | 基础组件 |
| `compiler/` | 图编译 |
| `runtime/` | 运行时执行 |
| `dflow/` | 分布式流框架 |
| `parser/` | 模型格式解析器 |
| `graph_metadef/` | 图元数据定义 |
| `tests/` | 测试套件 |

### AscendIR (AIR)
- 静态计算图，使用 DAG 结构
- 核心元素：Graph、Node、Tensor、Attribute、Data Edge、Control Edge
- 使用"锚点（Anchor）"系统实现

### 算子仓库
算子定义不在 GE 仓库中维护，在独立的仓库中定义（如 ops-math、ops-transformer 等）

## 开发规范
<<<<<<< Updated upstream
### gitcode pr/issue 操作
@.claude/skills/default-skills/SKILL.md
=======

### 提交代码/创建PR
**使用技能**: `gitcode-pr`
```
/skill gitcode-pr
```

### 读取 issue
**使用技能**: `gitcode-issue`
```
/gitcode-issue <issue_url 或 issue_number>
```
>>>>>>> Stashed changes

## 环境要求
- GCC >= 7.3.x
- Python 3 >= 3.9.x（需 `pip3 install coverage`）
- CMake >= 3.16.0（推荐 3.20.0）
- 需要安装 CANN Toolkit

## 语言
使用中文
