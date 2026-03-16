# D1 Extern Template 优化方案

## 目标
降低模板实例化耗时（当前占比 ~19%），通过显式实例化减少跨 TU 的重复模板实例化。

## 模板组合稳定性统计结果

### 高频模板 TopN

| 模板类型 | 总数 | 唯一组合 | Top1 覆盖率 | Top1 模式 |
|---------|------|---------|------------|----------|
| std::unordered_map | 290 | 4 | **49%** | `std::unordered_map<int64_t, uint64_t>` |
| std::array | 42 | 8 | **57%** | `std::array<uint32_t, kInputShapeSize>` |
| std::vector | 150 | 12 | 16% | `std::vector<int32_t>` (分散) |

### Extern Template 候选分析

**优先级排序**：
1. ✅ **std::array<uint32_t, kInputShapeSize>**
   - 高频（57.1%），组合有限
   - 预期收益：高

2. ✅ **std::unordered_map<int64_t, uint64_t>**
   - 高频（49%），跨文件重复
   - 预期收益：中-高

3. ❌ **std::vector<int32_t>**
   - 低覆盖率（16%），收益有限
   - 不推荐优先处理

## 实现方案

### 方案 1：最小可行原型（推荐）

**目标**：验证 extern template 在 ATT 场景下的可行性

**实现步骤**：

1. **生成显式实例化文件**
   ```cpp
   // autofuse_template_instantiations.cpp
   #include "autofuse_tiling_data.h"

   // 显式实例化高频模板
   template class std::array<uint32_t, kInputShapeSize>;
   template class std::unordered_map<int64_t, uint64_t>;
   ```

2. **在 tiling_func_common.h 添加 extern template 声明**
   ```cpp
   // autofuse_tiling_func_common.h
   #pragma once

   // Extern template 声明
   extern template class std::array<uint32_t, kInputShapeSize>;
   extern template class std::unordered_map<int64_t, uint64_t>;
   ```

3. **环境变量控制**
   ```bash
   export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1
   ```

### 方案 2：完整实现（后续优化）

**扩展范围**：
- 添加更多高频模板：`std::vector<uint32_t>`、`std::vector<bool>` 等
- 支持自定义模板：`FixedSizeHashMap`、`TernaryOp` 等

## 预期收益

### 保守估计

| 指标 | Baseline | 目标 | 依据 |
|------|----------|------|------|
| tpl_sec | 0.46s | **0.32s** | 减少 ~30%（目标） |
| TOTAL | 2.48s | **2.34s** | tpl_sec 下降带动总时间下降 |
| 加速比 | 1.0x | **1.06x** | 单文件 6% 提升 |

### 多文件场景

- 84 个文件串行：节省 ~12s（0.14s × 84）
- 84 个文件并行（-j8）：节省 ~1s（摊薄效果）

## 风险评估

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| ODR 违规 | 低 | 高 | 严格匹配模板参数组合 |
| 链接错误 | 中 | 中 | 单独编译实例化文件 |
| 兼容性 | 低 | 低 | 环境变量控制，默认关闭 |

## 验证计划

### 阶段 1：原型验证（当前）

- [ ] 生成 `autofuse_template_instantiations.cpp`
- [ ] 修改 `autofuse_tiling_func_common.h`
- [ ] 单文件 A/B 测试
- [ ] 验证 tpl_sec 下降

### 阶段 2：扩展验证（后续）

- [ ] 多文件 A/B 测试
- [ ] 添加更多模板类型
- [ ] 生产环境验证

## 下一步行动

1. 实现最小可行原型
2. 使用 CompilePerfG10R4 文件验证
3. 测量 tpl_sec 下降幅度
4. 评估是否扩展到生产环境
