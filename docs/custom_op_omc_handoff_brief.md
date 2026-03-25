# ATC 自定义算子生成 OMC：前置知识（精简版）

> 目的：给**新开对话**快速继承当前讨论，不重复铺垫。
> 范围：仅覆盖 **ATC 离线主线 + OMC(Mobile)**，不展开 Lite/Nano 全量细节。

## 0) 30 秒结论（先看这个）

1. 当前 OMC 路径是 `OM_FORMAT_MOBILE`，核心保存链在 `MobileModelHelper`，不是 Lite 的 `PreDavinciModel` 主链。
2. 你的判断基本正确：若 `kernel_def.args` 依赖 `PrepareExecute` 生成，则**必须在 `GenerateTask` 写 task 前准备好**（或在 `GenerateTask` 内先调再填）。
3. 因为 OMC 转换会直接消费 `ModelTaskDef.task.kernel`，且 `args_size==0` 的 task 会被跳过。
4. 已确认约束：
   - 自定义算子目录由**环境变量**定位（不是命令行参数）；
   - `PrepareExecute` 失败 => ATC 编译**直接失败**；
   - 仅面向图中的自定义 Sinkable 算子触发。

---

## 1) 已确认需求约束（冻结）

- 目标：支持带用户自定义算子的 AIR/ONNX 经 ATC 生成正确 OMC；各分区数据正确。
- 自定义算子实现：继承 `SinkableExecuteOp`，实现 `PrepareExecute`。
- 自定义算子 so / kernel.o 位于用户自定义算子目录。
- 路径发现：走环境变量机制（经 `PluginManager::GetCustomOpPath`）。
- 异常策略：`PrepareExecute` 任一失败，编译失败（fail-fast）。

---

## 2) 关键代码事实（最小证据）

### 2.1 OMC 真实落盘路径
- `compiler/api/generator/ge_generator.cc:1532-1534`：`IsMobile()` 时强制 `OM_FORMAT_MOBILE`。
- `base/common/helper/mobile_model_helper.cc:681`：`SaveToOmRootModel`。
- `base/common/helper/mobile_model_helper.cc:700`：`SaveToOmModel`。

### 2.2 OMC 使用的 task 来源
- `base/common/helper/mobile_model_helper.cc:613`：读取 `ge_model->GetModelTaskDefPtr()`。
- `base/common/helper/mobile_model_helper.cc:478-516`：`ConvertTaskDef` 将 `ModelTaskDef.task` 转 mobile task。
- `base/common/helper/mobile_model_helper.cc:484-486`：`kernel.args_size()==0` 直接 skip。

### 2.3 OMC 对 kernel_def 的依赖
- `base/common/helper/mobile_model_helper.cc:384-431`：`SetArgsAndFlowTable` 消费 `kernel.args()/args_size`。
- `base/common/helper/mobile_model_helper.cc:435-475`：`ConvertKernelDef` 读取 `kernel.context.args_format` 并改写 mobile args/flowtable。

### 2.4 当前 custom task 生成状态（关键风险点）
- `compiler/engines/custom_engine/custom_ops_kernel_builder.cc:52-63`：当前 `GenerateTask` 仅填最小字段（`op_index` 等），未见完整 `args/stub_func` 填充逻辑。

### 2.5 运行期已存在的 PrepareExecute 调用参考
- `runtime/v1/graph/load/model_manager/task_info/fe/custom_task_info.cc:223-239`：运行态 `CreateCustomOp` 后调用 `PrepareExecute`。

### 2.6 自定义 so 加载入口（ATC）
- `api/atc/main_impl.cc:1032-1038`：`GetCustomOpPath -> PluginManager::GetCustomOpPath`。
- `api/atc/main_impl.cc:1098-1137`：`LoadCustomOpLib` 加载插件 so 并注册。

---

## 3) 设计结论（当前推荐）

### 推荐方案 A（修正版）

时序建议：

1. 自定义 so 已加载（ATC 启动阶段）。
2. 编译期进入 custom task 生成前（或在 `GenerateTask` 内第一步），对目标 custom sinkable 算子执行一次 `PrepareExecute`。
3. 将其生成结果写入 `kernel_def.args/args_size/stub_func/context.args_format` 等 OMC 需要字段。
4. 再执行 OMC 转换与落盘（`MobileModelHelper`）。

> 关键点：`PrepareExecute` 必须发生在 OMC 消费 `ModelTaskDef` 之前。

---

## 4) 与 PreDavinciModel 的关系（避免误解）

- 参考价值：**调用时机与职责模式**（保存前统一做一次预处理/任务准备）。
- 不建议：把 OMC 路径硬绑 Lite 的 `PreDavinciModel` 实现体。
- 外部参考文档：`/Users/changan/code/ge/docs/pre_davinci_model_analysis.md`（该文也强调其主适用场景偏 Lite）。

---

## 5) 新对话仍需确认的 1 个决策

- “调用一次”的粒度：
  - A. **每个自定义算子节点一次**（同 op type 多节点则多次）；
  - B. 每个 op type 一次并复用结果。

> 当前尚未拿到最终确认。

---

## 6) 新对话建议开场（可直接复制）

```text
延续“ATC 自定义算子生成 OMC”方案讨论。已确认：
1) 走环境变量加载 custom op so；
2) PrepareExecute 失败即编译失败；
3) OMC 消费 ModelTaskDef.task.kernel，args_size==0 会被跳过；
4) 需保证 PrepareExecute 在 GenerateTask 完整填充 kernel_def 前完成。
请先回答：调用一次的粒度是“每节点一次”还是“每op type一次”？
然后给出最终方案（含接口变更点、时序图、UT/ST 验证清单）。
```

---

## 7) 渐进式阅读建议

- **只看第 0、3 节**：足够继续方案收敛。
- **需要代码落点**：补看第 2 节。
- **要重新建立上下文**：再看第 1、4、5、6 节。