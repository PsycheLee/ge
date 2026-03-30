# CONTEXT

## 1) 我们正在做什么

我们在 worktree 路径：
`/Users/changan/OrbStack/ubuntu/home/changan/code/ge/.worktrees/custom-op-offline-compile-support`

目标 demo：
`examples/custom_op/portable_add_custom`

目标是交付“自定义算子离线编译”最小可运行样例，链路包含：
1. 构建自定义算子交付件（`libcust_opapi.so`）与 kernel 产物目录；
2. 使用 C++ GE IR 构图导出 `single_add.air`；
3. 使用 `atc` 将 `.air` 转换为 `.om`（`soc_version=Ascend910B1`）。

执行方式：按用户要求，主 agent 负责调度/汇总，具体执行尽量由子 agent 在 Orb 环境完成。

---

## 2) 当前进展（已完成）

### A. 链路层面已打通（Orb 验证通过）
- 已在 Orb 成功执行 ATC 命令：
  - `atc --model=./single_add.air --framework=1 --output=./single_add --soc_version=Ascend910B1`
- 关键产物已确认存在：
  - `examples/custom_op/portable_add_custom/output/libcust_opapi.so`
  - `examples/custom_op/portable_add_custom/output/kernel/kernel_artifacts.txt`
  - `examples/custom_op/portable_add_custom/output/single_add.air`
  - `examples/custom_op/portable_add_custom/output/single_add.om`

### B. 工程改造已完成的部分
- `run.sh`：
  - 支持 `PORTABLE_ADD_SKIP_KERNEL_BUILD=1`（复用已有 kernel 文件）；
  - 自动扫描 `output/kernel/` 生成 `kernel_artifacts.txt`（不硬编码文件后缀）；
  - 执行前清理旧 `single_add.air/.om`，避免只读旧文件影响覆盖。
- `build_atc.sh`：固定 `--framework=1 --soc_version=Ascend910B1`。
- `ir/demo.cc`：已改回用户提供的 `~/code/demo.cc` 构图风格（`graph.h/types.h/tensor.h/ge_ir_build.h/all_ops.h` + `op::Data/op::Add` + `Graph::SaveToFile`）。
- `add_custom_kernel.py`：已从 PLACEHOLDER 升级为“真实 Triton 编译调用逻辑 + 失败提示 + 产物清单生成”。

---

## 3) 详细差距分析（哪些还没真正完成）

当前不是“纯空架子”，但**执行侧仍是半成品**。核心未完成项如下：

1. **自定义算子执行逻辑未落地（关键未完成）**
   - 文件：`examples/custom_op/portable_add_custom/src/custom_op.cpp`
   - 现状：`AddCustom::Execute(...)` 仅 `return GRAPH_FAILED;`
   - 新增明确要求：`custom_op.cpp` 应继承 `PortableOp`，并实现 `Execute/Serialize/Deserialize` 三个接口，对 kernel bin 实现序列化与反序列化。
   - 含义：虽然能产出 `.so/.air/.om`，但运行时并没有真实加载 kernel bin、组装参数并 launch，也尚未具备离线交付所需的 portable 序列化能力。

2. **全自动 kernel 编译链路在当前验收中未闭环**
   - 文件：`examples/custom_op/portable_add_custom/add_custom_kernel/add_custom_kernel.py`
   - 现状：脚本具备真实编译调用逻辑，但本次端到端验收使用了“手工放置 kernel + skip 编译”。
   - 含义：当前“可交付流程”成立，但“零手工、全自动生成 kernel 产物”尚未在目标环境稳定复现。

3. **README 与最终实操模式未完全对齐**
   - 文件：`examples/custom_op/portable_add_custom/README.md`
   - 现状：主要描述正常模式；需补充并突出“临时复用 kernel 文件模式（skip 开关）”和 Orb 环境依赖。

4. **任务板状态未持久化到任务系统**
   - 现状：本会话 TaskList 目前为空（历史任务已清空/不可见）；
   - 含义：进度以 `CONTEXT.md` 为准，后续若继续开发建议重建任务条目。

---

## 4) 下一步建议（按优先级）

### P0（功能真实性）
1. 实现 `custom_op.cpp` 的真实 Execute 逻辑（参考 `triton_add_custom/ge/src/custom_op.cpp` 路径思想）：
   - 读取 kernel 二进制；
   - 获取函数句柄；
   - 构造 host args；
   - 调用 ACL launch；
   - 返回 `GRAPH_SUCCESS/GRAPH_FAILED`。

### P1（自动化闭环）
2. 在 Orb 环境验证“非 skip 模式”可跑通：
   - `python3 add_custom_kernel/add_custom_kernel.py` 真正生成可用 kernel 产物；
   - `bash run.sh` 全流程不依赖手工拷贝文件。

### P2（文档与可维护性）
3. 更新 README：
   - 增加标准模式与临时复用模式双路径；
   - 明确 Orb 环境变量与常见 ATC 依赖问题；
   - 给出最小排错命令。

---

## 5) 当前风险点

1. **“产物可生成”不等于“算子可执行”**：Execute 未实现是当前最大真实差距。
2. **环境敏感性高**：ATC/Python/OPP 工具链波动会影响复现。
3. **本地诊断噪音**：macOS clang 对 CANN 头文件告警不代表 Orb 实际失败。

---

## 6) 当前结论（简版）

- 不是空架子：离线链路（`.so + .air + .om`）已打通并验证。
- 但也不是最终成品：`custom_op.cpp` 真实执行逻辑尚未实现，仍需继续开发。
