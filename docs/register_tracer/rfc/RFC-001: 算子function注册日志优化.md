# RFC-001: 算子Function注册日志优化

## 1. 摘要

本RFC阐述GE（Graph Engine）优化算算子function注册日志的整体设计方案。

针对GE日志中加载的算子function多且乱、难以有效辅助定位的问题，本RFC引入`OpImplRegistryTracer`，独立存储算子所有function的注册信息，并在so加载流程结束后统一输出算子注册信息。

## 2. 背景现状

### 2.1 当前注册机制

#### 2.1.1 算子so内容分类

算子so中存储三类内容：

- `算子原型`：以宏REG_OP注册
- `入图函数`：包含infer_shape、infer_shape_range、infer_datatype等
- `tiling系列函数`：包含tiling_parse、tiling、compile_info_creator、compile_info_deleter、op_execute_func等

#### 2.1.2 so文件清单

GE提供了支持不同场景的so入图能力，各so文件及其预期内容如下：

| so名 | 场景 | 预期内容 |
|------|------|----------|
| libcust_opapi.so | 自定义算子编译 | 算子原型、入图函数、tiling系列函数 |
| libcust_opproto_rt2.0.so | 自定义算子编包 | 算子原型、入图函数 |
| libcust_opmaster_rt2.0.so | 自定义算子编包 | tiling系列函数 |
| libopsproto.so | 内置算子rt1.0场景 | 算子原型、入图函数 |
| libopsproto_rt2.0.so | 内置算子rt2.0场景 | 算子原型、入图函数 |
| libopsproto_rt.so | 内置算子rt2.0场景 | 算子原型、入图函数 |
| libopmaster_rt2.0.so | 内置算子rt2.0场景 | tiling系列函数 |
| liboptiling.so | 内置算子rt1.0场景 | tiling系列函数 |
| libopgraph_transformer.so | 内置算子transformer仓 | 算子原型、入图函数 |
| libopgraph_math.so | 内置算子math仓 | 算子原型、入图函数 |
| libopgraph_cv.so | 内置算子cv仓 | 算子原型、入图函数 |
| libopgraph_nn.so | 内置算子nn仓 | 算子原型、入图函数 |
| libopgraph_legacy.so | 内置算子 | 算子原型、入图函数 |
| libophost_math.so | 内置算子transformer仓 | tiling系列函数 |
| libophost_nn.so | 内置算子math仓 | tiling系列函数 |
| libophost_cv.so | 内置算子cv仓 | tiling系列函数 |
| libophost_legacy.so | 内置算子 | tiling系列函数 |

#### 2.1.3 so加载策略

- 自定义算子的so优先加载
- 在没有内置算子math、cv、nn、legacy的so的情况下，加载内置算子rt1.0、rt2.0场景的so
- 在加载so的过程中，先注册的func生效

### 2.2 存在问题

#### 2.2.1 算子注册问题

1. 不同的so可能注册了同一个算子的同一个函数，但实现不同，可能引发执行的函数不符合预期
2. 算子预期的so未加载成功，导致预期的注册函数找不到或走入了不符合预期的func
3. 算子的so成功加载，但对应的func未注册到该so中

#### 2.2.2 日志定位问题

1. so加载的日志打印多，难以判别算子的日志打印来自哪个so
2. 不同的so都有某一个算子的打印，难以判别算子的某一个function取自哪个so

## 3. 设计目标

优化算子的function注册信息打印，实现以下目标：

- 每个算子仅打印一条function注册日志
- 清晰展示算子注册了哪些function
- 明确每个function有哪些so注册
- 标识最终生效的function来自哪个so

## 4. 详细设计

### 4.1 注册机制架构

当前的注册机制分为3个层级：

1. **算子层**：so被加载时通过static初始化完成注册，每个so将functions注册到自己的`OpImplRegistry`
2. **框架层**：框架加载所有so完成注册，获取so所有function注册信息，保存在`OpImplFunctions`中
3. **进程层**：通过`MergeTypesToImpl`完成进程空间内所有算子注册函数的合并

新增的`OpImplRegistryTracer`在`MergeTypesToImpl`函数内部合并function的过程中记录所有算子的function注册信息。

### 4.2 架构设计

![](./pictures/OpImplRegisterTracer.png)

### 4.3 类设计

![](./pictures/OpImplRegisterTracerClass.png)

### 4.4 数据结构设计

#### 4.4.1 OpImplRegistryTracer核心成员

```cpp
class OpImplRegistryTracer {
private:
    std::vector<std::string> soPaths;
    std::unordered_map<std::string, OpFuncInfo> op_to_funcs;
};
```

| 成员变量 | 类型 | 说明 |
|----------|------|------|
| soPaths | std::vector<std::string> | 保存所有加载的so的路径 |
| op_to_funcs | std::unordered_map<std::string, OpFuncInfo> | key: 算子名，value: 算子func及所有注册该func的so来源 |

#### 4.4.2 OpFuncInfo结构

```cpp
struct OpFuncInfo {
    std::unordered_map<std::string, std::vector<int>> func_to_sos;
};
```

| 成员变量 | 类型 | 说明 |
|----------|------|------|
| func_to_sos | std::unordered_map<std::string, std::vector<int>> | key: 算子的func名，value: 该func所注册的so的下标（func始终用最先注册该func的so） |

### 4.5 接口设计

| 接口名 | 参数 | 返回值 | 功能描述 |
|--------|------|--------|----------|
| AddSoPath | const std::string& soPath | void | 添加so路径，记录加载的so |
| GetIndexBySoPath | const std::string& soPath | int | 根据so路径获取对应的下标 |
| RecordFunctionFromSo | const std::string& opName, const std::string& funcName, const std::string& soPath | void | 记录function的so来源 |
| PrintAllOp | void | void | 打印所有算子的注册信息 |

### 4.6 日志输出格式

```
[OpImplRegistryTracer] Operator: Add, Functions: (InferShape: registered from [0, 1])(Tiling: registered from [1])...
```

说明：
- `[0, 1]`表示该function从索引为0和1的so中注册
- 第一个索引（0）为生效的so

## 5. 实现方案

### 5.1 实现步骤

1. 定义`OpImplRegistryTracer`类及相关数据结构
2. 在so加载流程中调用`AddSoPath`记录so路径
3. 在`MergeTypesToImpl`函数中调用`RecordFunctionFromSo`记录function来源
4. 在所有so加载完成后调用`PrintAllOp`输出注册信息

### 5.2 影响范围

| 影响类型 | 具体内容 |
|----------|----------|
| 影响模块 | 算子注册模块、日志模块 |
| 影响接口 | MergeTypesToImpl函数 |
| 新增文件 | op_impl_registry_tracer.h、op_impl_registry_tracer.cc |

### 5.3 风险评估

| 风险项 | 风险等级 | 应对措施 |
|--------|----------|----------|
| 性能影响 | 低 | 仅在so加载时记录，不影响运行时性能 |
| 内存占用 | 低 | 仅保存路径和索引信息，内存占用可忽略 |
| 兼容性 | 低 | 新增功能，不影响现有逻辑 |

## 6. 测试方案

### 6.1 功能测试

| 测试场景 | 验证内容 |
|----------|----------|
| 单个so加载 | 验证单个so加载时的日志输出 |
| 多so不同function | 验证多个so加载同一算子不同function的日志输出 |
| 多so同一function | 验证多个so加载同一算子同一function的日志输出 |
| so加载失败 | 验证so加载失败场景的日志输出 |

### 6.2 性能测试

| 测试项 | 测试内容 |
|--------|----------|
| 内存占用 | 测试大量算子注册时的内存占用 |
| 启动时间 | 测试日志输出对启动时间的影响 |

