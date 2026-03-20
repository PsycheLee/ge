# RFC-001: 算子Function注册日志优化

## 1. 摘要

当前算子函数注册日志记录杂乱，难以辅助问题定位。本RFC引入`OpImplRegistryTracer`，在so加载完成后统一输出注册日志，清晰展示算子函数注册来源及生效路径。

## 2. 背景现状

### 2.1 算子so内容分类

算子so包含两类内容：

- `算子原型`：通过REG_OP宏注册
- `算子交付件`：infer_shape、infer_shape_range、infer_datatype、tiling_parse、tiling、compile_info_creator、compile_info_deleter、op_execute_func等

### 2.2 so文件清单

| so名 | 场景 | 预期交付件 |
|------|------|----------|
| libcust_opapi.so | 自定义算子编译 | 算子原型、infer_shape、infer_datatype、tiling、tiling_parse等 |
| libcust_opproto_rt2.0.so | 自定义算子编包 | 算子原型、infer_shape、infer_datatype等 |
| libcust_opmaster_rt2.0.so | 自定义算子编包 | tiling、tiling_parse等 |
| libopsproto.so | 内置算子rt1.0 | 算子原型、infer_shape、infer_datatype等 |
| libopsproto_rt2.0.so | 内置算子rt2.0 | 算子原型、infer_shape、infer_datatype等 |
| libopsproto_rt.so | 内置算子rt2.0 | 算子原型、infer_shape、infer_datatype等 |
| libopmaster_rt2.0.so | 内置算子rt2.0 | tiling、tiling_parse等 |
| liboptiling.so | 内置算子rt1.0 | tiling、tiling_parse等 |
| libopgraph_transformer.so | 内置算子transformer仓 | 算子原型、infer_shape、infer_datatype等 |
| libopgraph_math.so | 内置算子math仓 | 算子原型、infer_shape、infer_datatype等 |
| libopgraph_cv.so | 内置算子cv仓 | 算子原型、infer_shape、infer_datatype等 |
| libopgraph_nn.so | 内置算子nn仓 | 算子原型、infer_shape、infer_datatype等 |
| libopgraph_legacy.so | 内置算子 | 算子原型、infer_shape、infer_datatype等 |
| libophost_math.so | 内置算子math仓 | tiling、tiling_parse等 |
| libophost_nn.so | 内置算子nn仓 | tiling、tiling_parse等 |
| libophost_cv.so | 内置算子cv仓 | tiling、tiling_parse等 |
| libophost_legacy.so | 内置算子 | tiling、tiling_parse等 |

### 2.3 so加载策略

- 自定义算子so优先加载
- math、cv、nn、legacy的so不存在时，加载rt1.0/rt2.0场景so
- 同一函数先注册先生效

### 2.4 存在问题

#### 2.4.1 算子注册问题

1. 多so注册同一算子的同一函数，实现可能不同
2. 预期so未加载成功，函数缺失或走入非预期函数
3. so加载成功，但函数未正确打包

#### 2.4.2 日志定位问题

1. so加载日志过多，难以判断来源
2. 多so打印同一算子，难以判断函数实际取自哪个so

## 3. 设计目标

- 每个算子仅输出一条函数注册日志
- 清晰展示算子注册的函数列表
- 明确每个函数的so注册来源
- 标识最终生效的函数来源

## 4. 详细设计

### 4.1 核心思路

引入`OpImplRegistryTracer`追踪器，在so加载过程中记录算子函数注册信息，加载完成后统一输出。

### 4.2 注册机制架构

当前注册机制分为三层：

1. **算子层**：so加载时通过static初始化完成注册，函数注册到各so的`OpImplRegistry`
2. **框架层**：框架获取 so的函数注册信息，保存到`OpImplFunctions`
3. **进程层**：`MergeTypesToImpl`完成进程内所有算子函数合并

`OpImplRegistryTracer`在`MergeTypesToImpl`过程中记录所有算子的函数注册信息。

### 4.3 架构设计

![](./pictures/OpImplRegisterTracer.png)

### 4.4 类设计

![](./pictures/OpImplRegisterTracerClass.png)

### 4.5 数据结构设计

```cpp
class OpImplRegistryTracer {
private:
    std::vector<std::string> soPaths;                          // 所有加载的so路径
    std::unordered_map<std::string, OpFuncInfo> op_to_funcs;   // 算子名 -> 函数及so来源
};

struct OpFuncInfo {
    std::unordered_map<std::string, std::vector<int>> func_to_sos;  // 函数名 -> 注册该函数的so下标集合
};
```

### 4.6 接口设计

| 接口名 | 参数 | 返回值 | 功能描述 |
|--------|------|--------|----------|
| AddSoPath | const std::string& soPath | void | 添加so路径 |
| GetIndexBySoPath | const std::string& soPath | int | 获取so下标 |
| RecordFunctionFromSo | const std::string& opName, const std::string& funcName, const std::string& soPath | void | 记录函数so来源 |
| PrintAllOp | void | void | 打印所有算子注册信息 |

### 4.7 日志输出设计

**日志格式**：

```
[OpImplRegistryTracer] SoPath:(0, /path/to/libcust_opapi.so)(1, /path/to/libopsproto.so)
[OpImplRegistryTracer] Operator: Add, Functions: (InferShape: registered from [0, 1])(Tiling: registered from [1])
```

**格式说明**：

| 日志字段 | 含义 |
|----------|------|
| `SoPath:(0, ...)(1, ...)` | 本次加载的所有so路径及索引 |
| `[0, 1]` | 函数从so 0和1注册 |
| 索引顺序 | 第一个索引表示生效的so |

**痛点解决对照**：

| 痛点 | 解决方式 |
|------|----------|
| 多so注册同一函数，不知哪个生效 | `[0, 1]`中索引0为生效so |
| 函数未打包进so | 查看函数列表确认是否有缺失 |
| 日志分散难以定位 | 统一输出，格式清晰 |
| 难以判断函数来源 | 日志明确标注函数注册的so索引 |
| 预期so未加载 | SoPath日志可确认so是否被加载 |

## 5. 实现方案

### 5.1 实现步骤

1. 定义`OpImplRegistryTracer`类及数据结构
2. so加载流程中调用`AddSoPath`记录so路径
3. `MergeTypesToImpl`中调用`RecordFunctionFromSo`记录函数来源
4. so加载完成后调用`PrintAllOp`输出注册信息

### 5.2 影响范围

| 影响类型 | 具体内容 |
|----------|----------|
| 影响模块 | 算子注册模块、日志模块 |
| 影响接口 | MergeTypesToImpl函数 |
| 新增文件 | op_impl_registry_tracer.h、op_impl_registry_tracer.cc |

### 5.3 风险评估

| 风险项 | 风险等级 | 应对措施 |
|--------|----------|----------|
| 性能影响 | 低 | 仅在so加载时记录 |
| 内存占用 | 低 | 仅保存路径和索引信息 |
| 兼容性 | 低 | 新增功能，不影响现有逻辑 |

## 6. 测试方案

| 测试场景 | 验证内容 |
|----------|----------|
| 单so加载 | 单so加载时的日志输出 |
| 多so不同函数 | 多so加载同一算子不同函数的日志 |
| 多so同一函数 | 多so加载同一算子同一函数的日志 |
| so加载失败 | so加载失败场景的日志 |
