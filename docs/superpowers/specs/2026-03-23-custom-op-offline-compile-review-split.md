# 自定义算子离线编译链路改造（方案B）代码检视报告（按 Commit 拆分）

> 目标：将本次改造按 committor 易审阅的粒度拆分，明确每批改动的目的、范围、评审关注点与风险。

## 1. 背景与评审原则

本次改造采用方案B：**GE 不解析 custom_kernels payload，仅负责透传；具体反序列化由 custom op 自身完成**。

为降低评审复杂度，建议拆分为“接口能力 → 工厂加载能力 → OM 分区接入与主流程串联 → UT 覆盖增强”四个 commit。

---

## 2. 建议 Commit 拆分

### Commit 1：引入可序列化子基类（基础能力）

**建议 message**
- `feat(custom-op): add SerializableCustomOp for custom kernel serialization`

**改动目的**
- 保持 `BaseCustomOp` 仅承载执行能力，新增可序列化能力基类，确保旧 custom op 无需改造即可兼容。

**主要文件**
- `inc/graph_metadef/external/graph/custom_op.h`

**关键改动**
- `BaseCustomOp` 仅保留 `Execute`。
- 新增 `SerializableCustomOp : public BaseCustomOp`，提供默认 `Serialize/Deserialize`。
- 保持 `REG_AUTO_MAPPING_OP` 注册与 `BaseOpCreator` 类型不变，避免破坏现有注册路径。

**评审关注点**
- 旧 custom op（仅继承 `BaseCustomOp`）是否仍可编译/注册/执行。
- 新增能力是否仅影响离线 custom_kernels 路径，不影响运行态执行路径。

**风险与回归点**
- 风险低，重点关注类型分层后调用点是否完成能力识别。

---

### Commit 2：CustomOpFactory 增加 custom_kernels 加载入口并完善并发/参数保护

**建议 message**
- `feat(custom-op): add custom kernels partition loader in factory`

**改动目的**
- 新增统一加载入口，让 GE 在加载时将 payload 透传给具备可序列化能力的 custom op `Deserialize`。
- 同步修复工厂在并发与空 creator 场景下的稳定性问题。

**主要文件**
- `inc/graph_metadef/graph/custom_op_factory.h`
- `inc/graph_metadef/graph/custom_op_factory_impl.h`
- `graph_metadef/graph/normal_graph/custom_op_factory.cc`
- `graph_metadef/graph/normal_graph/custom_op_factory_impl.cc`

**关键改动**
- 新增接口：`CustomOpFactory::LoadCustomKernelsPartition(const uint8_t *data, size_t len)`。
- impl 增加同名实现，流程为：
  1) 校验 `data/len`；
  2) 拷贝当前 creator 快照；
  3) 逐个创建 `BaseCustomOp` 并识别是否为 `SerializableCustomOp`；
  4) 仅对 `SerializableCustomOp` 调用 `Deserialize(data, len)`；
  5) 任一 `Deserialize` 失败立即返回错误码。
- `CustomOpFactoryImpl` 加 `std::mutex`，保护 creator map 的读写。
- 注册时拒绝 `nullptr creator`，创建时增加空 creator 二次保护。

**评审关注点**
- 锁粒度是否合理（避免长时间持锁执行用户代码）。
- 错误传播策略是否一致（`SerializableCustomOp::Deserialize` 失败立即中断并返回）。
- 非可序列化 `BaseCustomOp` 是否按兼容策略平滑跳过。

**风险与回归点**
- 中低风险；若第三方 custom op 行为异常，需确认不会导致死锁或未定义行为。

---

### Commit 3：新增 OM 分区类型并接入 ModelHelper 保存/加载主流程（核心闭环）

**建议 message**
- `feat(model-helper): persist and restore CUSTOM_KERNELS model partition`

**改动目的**
- 在离线编译保存期写入 `CUSTOM_KERNELS` 分区。
- 在加载期读取该分区并调用工厂入口恢复 custom op 数据。

**主要文件**
- `inc/framework/common/types.h`
- `base/common/helper/om_file_helper.cc`
- `inc/framework/common/helper/model_helper.h`
- `base/common/helper/model_helper.cc`

**关键改动**
- 新增分区类型：`ModelPartitionType::CUSTOM_KERNELS = 26`。
- OM 读取合法分区集合加入 `CUSTOM_KERNELS`，并调整增量分区上限。
- `ModelHelper` 新增：
  - `SaveCustomKernelsPartition(...)`
  - `LoadCustomKernels(...)`
- 保存链路接入：
  - `SaveToOmModel(...)`
  - `SaveToOmRootModel(...)`
- 保存时仅对 `SerializableCustomOp` 调用 `Serialize`，普通 `BaseCustomOp` 直接跳过。
- 加载链路接入：
  - `GenerateGeRootModel(...)` 中按顺序：
    - `LoadOpSoBin(...)`
    - `LoadCustomKernels(...)`
    - `LoadTilingData(...)`
- 加载时仅对 `SerializableCustomOp` 调用 `Deserialize`，普通 `BaseCustomOp` 直接跳过。

**评审关注点**
- 分区号与既有分区定义是否冲突。
- 保存/加载顺序是否满足依赖关系（custom kernels 在 tiling 之前恢复）。
- 无 registered custom op 场景是否平滑返回（不影响主链路）。

**风险与回归点**
- 中风险；涉及模型文件分区元信息与读写主链路，需重点关注兼容旧模型路径与错误码稳定性。

---

### Commit 4：UT 更新与新增覆盖（鲁棒性增强）

**建议 message**
- `test(custom-op): add load partition tests and relax registry-count assertions`

**改动目的**
- 为新增加载接口补齐最小正反向覆盖。
- 降低 UT 对全局注册状态的脆弱依赖。

**主要文件**
- `tests/ge/ut/ge/graph/custom_ops_stub.h`
- `tests/ge/ut/ge/graph_ir/ge_custom_op_factory_unittest.cc`

**关键改动**
- stub 中保留普通 `BaseCustomOp`，并新增 `SerializableCustomOp` 测试桩。
- UT 新增：
  - `load_custom_kernels_partition_invalid_data`
  - `load_custom_kernels_partition_empty_registry`
  - `load_custom_kernels_partition_with_registered_op_success`
  - `load_custom_kernels_partition_with_registered_op_failed`
- `get_all_ops` 从固定数量断言改为包含性断言（`std::any_of`）。
- `register_custom_op_creator` 增加空 creator 返回码断言。

**评审关注点**
- 用例是否覆盖新增入口的参数非法、空注册、正常路径。
- 断言策略是否消除跨用例共享状态导致的脆弱性。

**风险与回归点**
- 低风险，主要是测试健壮性提升。

---

## 3. 推荐提交顺序

1. Commit 1（接口基座）
2. Commit 2（工厂入口与稳定性）
3. Commit 3（模型分区与主流程闭环）
4. Commit 4（UT 覆盖）

该顺序满足依赖关系：先有接口与工厂能力，再接主流程，最后补齐测试。

---

## 4. committor 快速审阅清单

- [ ] `BaseCustomOp` 是否保持最小执行接口，`SerializableCustomOp` 是否正确承载序列化能力。
- [ ] `CustomOpFactoryImpl` 并发保护与空 creator 校验是否完整。
- [ ] `CUSTOM_KERNELS=26` 与分区合法性校验是否一致。
- [ ] `ModelHelper` 保存/加载接入点与调用顺序是否正确。
- [ ] `LoadCustomKernels` 是否仅对 `SerializableCustomOp` 调用 `Deserialize`，并在普通 `BaseCustomOp` 场景无副作用。
- [ ] 新增 UT 是否覆盖非法参数、空注册、成功路径。
- [ ] UT 是否避免固定总数断言造成的脆弱失败。

---

## 5. 结论

本拆分方案将“能力建设、流程接入、测试补齐”分层提交，评审可读性高，且每个 commit 都具备明确目的与边界，适合团队内 committor 逐批审阅与风险收敛。
