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

## 2) 当前进展（本轮更新）

### A. 代码侧已完成（PortableOp 编解码链路已接入）
- 文件：`examples/custom_op/portable_add_custom/src/custom_op.cpp`
- 已从 `EagerExecuteOp` 升级为 `PortableOp`，并实现 `Execute/Serialize/Deserialize` 三接口。
- 按最新约束实现：
  - `Serialize`：从固定文件 `output/kernel/addcustom_kernel_bin.o` 读取二进制并写入 `buffer`；
  - `Deserialize`：将传入 `buffer` 落盘到 `output/kernel/addcustom_kernel_bin.o`；
  - `Execute`：不做读文件初始化，仅做最小可用性校验（已反序列化成功 + 文件存在且非空）。
- 本次明确不引入额外 header（magic/version/size），按用户要求直接处理 payload。

### B. 流程侧现状（Orb）
- `run.sh` 的 [1/3] 构建成功；[2/3] AIR 生成成功。
- [3/3] ATC 转 OM 当前在环境侧失败（不是 demo 代码语义失败）。
- 直接在 output 目录运行 ATC 也复现环境问题。

### C. 关键命令与结果（本轮）
- 在 Orb 校验 CANN 头文件：`PortableOp/Serialize/Deserialize` 已存在。
- 在 output 目录执行：
  - `atc --model=./single_add.air --framework=1 --output=./single_add --soc_version=Ascend910B1`
  - 会话中出现过两类环境错误：
    1) `ccec` 路径缺失；
    2) Python 模块缺失（`numpy`/`tbe`，当前重点是 `tbe/te/topi`）。
- 结论：当前阻塞点在 ATC/TBE 环境，而非 `portable_add_custom` 代码编解码实现。

---

## 3) 差距分析（当前还没完成的）

1. **最终 OM 产物未稳定落地（当前 P0 阻塞）**
   - 表现：`single_add.om` 尚未在本轮环境下稳定生成。
   - 原因：ATC 环境依赖不完整（TBE 相关模块与/或工具链路径）。

2. **“Serialize payload 被写入 OM partition”尚未完成证据闭环**
   - 目前只完成了代码实现与调用路径准备；
   - 但由于 ATC 失败，无法完成 OM 级别验证（例如解析 partition 或通过加载阶段观察 Deserialize 结果）。

3. **Execute 仍是最小校验语义，不是最终真实 launch**
   - 现阶段目标是先打通离线编译与编解码链路；
   - 若要进入“算子真实执行”验收，仍需补 ACL launch 路径。

---

## 4) 下一步建议（按优先级）

### P0（先解阻塞）
1. 修复 Orb 的 ATC/TBE 环境：
   - 确认 `set_env.sh` 对应的 Python 路径；
   - 确认 `tbe/te/topi` 可被 ATC 进程导入；
   - 确认 `ccec` 工具链路径可见。
2. 在 `output/` 目录直接复跑：
   - `/home/changan/Ascend/cann-9.0.0/bin/atc --model=./single_add.air --framework=1 --output=./single_add --soc_version=Ascend910B1`

### P1（完成离线链路验收）
3. 生成 `single_add.om` 后，验证“custom kernel payload 已进入 OM”：
   - 结合 GE 的 custom kernels partition 加载链路做定向校验；
   - 至少补一条可复现证据（日志或检查脚本输出）。

### P2（后续增强）
4. 若进入运行时正确性验收，再补 `Execute` 的真实 kernel launch 路径（ACL 调用）。

---

## 5) 当前风险点

1. **环境敏感性高**：ATC/Python/TBE/工具链路径任一不一致都会导致转 OM 失败。
2. **链路验收尚未闭环**：当前处于“前两步通过，最后一步环境阻塞”。
3. **功能边界需明确**：现有 `Execute` 为最小校验，不代表最终算子计算正确性。

---

## 6) 当前结论（简版）

- 代码侧：`PortableOp + Serialize/Deserialize` 已按最新要求实现（文件读写 payload 方案已落地）。
- 流程侧：离线编译链路已推进到最后一步，当前卡在 ATC 环境问题导致 `.om` 未稳定生成。
- 下一步：先修复 Orb 的 ATC/TBE 环境，再完成 `.om` 生成与 payload 入 OM 证据闭环。
