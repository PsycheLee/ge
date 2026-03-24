## 背景
1. A5 之前的版本，算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. A5 版本，算子输出内存分配规则变更，只需要做 **32对齐**

前面你已经做了一些适配了，见 @docs/superpowers/specs ，commit 77e0225e529ce8f81eee70785d44b78c1bd810c7到c88abd57f2de68d28911dcc5c4faf9130a6e7da4。现在还有下面的接口同样需要适配，请设计方案。

## 已完成 (2026-03-24)

以下接口已完成 A5 平台适配：

- [x] HcclResult AutoTuningHcomGraphOptimizer::CalcHCCLOutputMemSize
- [x] HcclResult HcomOpUtils::GetTensorMemSize
- [x] HcclResult HCCLOpsKernelBuilder::CalcHCCLOutputMemSize
- [x] HcclResult HcomGraphOptimizer::CalcHCCLOutputMemSize
- [x] Status TensorComputeUtil::GetTensorSizeByDataType
- [x] Status CalcTensorSize (通过调用 GetTensorSizeByDataType 间接适配)

### 实现详情

详见：
- 设计文档：`docs/superpowers/specs/2026-03-24-hccl-nn-engine-memory-alignment-a5-adaptation-design.md`
- 实现计划：`docs/superpowers/plans/2026-03-24-hccl-nn-engine-memory-alignment-a5-adaptation.md`

### 提交记录

```
44f8f423 feat(nn_engine): adapt TensorComputeUtil::GetTensorSizeByDataType for A5
3703c6c5 feat(hccl): adapt HCCLOpsKernelBuilder::CalcHCCLOutputMemSize for A5
4931793d feat(hccl): adapt AutoTuningHcomGraphOptimizer::CalcHCCLOutputMemSize for A5
b20815a1 feat(hccl): adapt HcomGraphOptimizer::CalcHCCLOutputMemSize for A5
c2f4a0c2 feat(hccl): adapt GetTensorMemSize for A5 platform
551ce30b feat(hccl): add GetPaddingSizeFromSocSpec public function
```

### 实现策略

1. **HCCL 模块**：在 `hcom_op_utils.h` 中添加公共函数 `GetPaddingSizeFromSocSpec`，使用 `std::call_once` 缓存 padding_size 查询结果，各 CalcHCCLOutputMemSize 函数调用此公共函数。

2. **nn_engine 模块**：独立实现缓存函数，修改 `GetTensorSizeByDataType` 使用动态 padding_size。

3. **对齐公式**：保持各模块现有风格
   - HCCL：`((size + 32 + padding_size - 1) / 32) * 32`
   - nn_engine：`((size + 31) / 32) * 32 + padding_size`