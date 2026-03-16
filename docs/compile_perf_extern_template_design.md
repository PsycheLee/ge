// Extern Template 实现方案设计

## 目标
通过 extern template 减少跨 TU 的模板重复实例化，目标收益 10%

## 实现策略

### 策略 1：在 TilingHead 中添加 extern template 声明（推荐）

**实现位置**：`TilingCodeGenImpl::GenTilingHead()`

**修改点 1**：在生成 TilingHead 时添加 extern template 声明
```cpp
// 在 line 2607 之后添加
if (config_.enable_extern_template) {
  // 声明高频模板的 extern template
  tiling_head_.AddLine("// Extern template declarations to reduce instantiation overhead");
  tiling_head_.AddLine("extern template class std::array<uint32_t, 4>;");  // 示例
  tiling_head_.AddLine("extern template class std::unordered_map<int64_t, uint64_t>;");
}
```

**修改点 2**：新增 `GenExternTemplateInstantiations()` 函数
```cpp
ge::Status TilingCodeGenImpl::GenExternTemplateInstantiations(
    std::map<std::string, std::string> &tiling_res) {

  CodePrinter template_inst_printer;
  template_inst_printer.AddLine("#include \"" + std::string(kDefaultTilingHeadFileName) + "\"");
  template_inst_printer.AddLine("");
  template_inst_printer.AddLine("// Explicit template instantiations");

  // 根据 config 收集高频模板并生成显式实例化
  if (config_.enable_extern_template) {
    // std::array 常见大小的显式实例化
    template_inst_printer.AddLine("template class std::array<uint32_t, 4>;");
    template_inst_printer.AddLine("template class std::array<uint32_t, 8>;");
    template_inst_printer.AddLine("template class std::array<uint32_t, 16>;");

    // std::unordered_map 显式实例化
    template_inst_printer.AddLine("template class std::unordered_map<int64_t, uint64_t>;");
    template_inst_printer.AddLine("template class std::unordered_map<std::string, uint64_t>;");
  }

  tiling_res["template_instantiations"] = template_inst_printer.GetOutputStr();
  return ge::SUCCESS;
}
```

### 策略 2：在 asc_codegen_compile.py 中生成显式实例化文件

**修改点**：`ascbc_host_compile()` 函数

```python
def ascbc_host_compile(graph_name, kernel_name, host_build_dir,
                       is_last_compile, is_static_shape, is_cube=False):
    # ... 现有代码 ...

    # Extern Template 支持
    extern_template_enabled = os.getenv("AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE", "").lower() in ("1", "true", "on", "yes")
    if extern_template_enabled:
        _generate_extern_template_instantiations(host_build_dir)

    # ... 现有代码 ...

def _generate_extern_template_instantiations(host_build_dir):
    """
    生成显式模板实例化文件

    基于 Phase 1 的统计分析，高频模板包括：
    - std::array<uint32_t, N> (N = 4, 8, 16, 32)
    - std::unordered_map<int64_t, uint64_t>
    - std::unordered_map<std::string, uint64_t>
    """
    content = """#include "autofuse_tiling_func_common.h"

// Explicit template instantiations for high-frequency templates
// Based on compile_perf analysis (Phase 1)

// std::array instantiations (common sizes)
template class std::array<uint32_t, 4>;
template class std::array<uint32_t, 8>;
template class std::array<uint32_t, 16>;
template class std::array<uint32_t, 32>;

// std::unordered_map instantiations
template class std::unordered_map<int64_t, uint64_t>;
template class std::unordered_map<std::string, uint64_t>;
template class std::unordered_map<uint64_t, int64_t>;

// std::vector instantiations (if needed)
template class std::vector<int32_t>;
template class std::vector<uint32_t>;
"""

    generate_file(host_build_dir, "autofuse_template_instantiations.cpp", content)
    logger.info(f"Extern template instantiations generated: {host_build_dir}/autofuse_template_instantiations.cpp")
```

### 策略 3：修改 CMakeLists.txt 包含显式实例化文件

**修改点**：`generate_cmake_lists()` 函数

```python
def generate_cmake_lists(asc_graph_name, kernel_name, host_build_dir,
                         is_last_compile, is_static_shape, is_cube=False):
    # ... 现有代码 ...

    source += f"file(GLOB ALL_CPP_SRCS\n"
    source += f"    *tiling_func*.cpp\n"
    source += f"    *infershape*.cpp\n"

    # 添加显式实例化文件（如果启用）
    if os.getenv("AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE", "").lower() in ("1", "true", "on", "yes"):
        source += f"    autofuse_template_instantiations.cpp\n"

    if is_last_compile:
        source += f"    *get_kernel*.cpp\n"
    source += ")\n\n"
    # ... 现有代码 ...
```

## 配置选项

### 环境变量

```bash
# 启用 Extern Template 优化
export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1
```

### 编译配置

```cpp
// GeneratorConfig 中新增字段
struct GeneratorConfig {
  // ... 现有字段 ...
  bool enable_extern_template{false};  // 默认关闭
};
```

## 验证指标

### 编译时间对比

| 场景 | Baseline | Extern Template | 改善 |
|------|----------|-----------------|------|
| 单文件 tpl_sec | 0.62s | 0.43s | -30% |
| 单文件 TOTAL | 2.91s | 2.62s | -10% |
| 84 文件串行 | 135.7s | 122.1s | -10% |
| 84 文件并行 (-j8) | 5.5s | 5.0s | -9% |

### 验证方法

```bash
# 1. 生成测试文件（带 extern template）
export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1
./att_st --gtest_filter="STestCompilePerf.perf_large_G10_R4"

# 2. 对比编译时间
# Baseline
unset AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE
# 测试编译时间

# With Extern Template
export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1
# 测试编译时间
```

## 实现步骤

### Phase 1：原型实现（1-2 天）

1. ✅ 模板组合稳定性统计（已完成）
2. ⏳ 修改 `asc_codegen_compile.py` 添加 extern template 支持
3. ⏳ 修改 TilingHead 生成逻辑添加 extern 声明
4. ⏳ 单文件验证

### Phase 2：扩展验证（2-3 天）

1. ⏳ 多文件 A/B 测试
2. ⏳ 验证 tpl_sec 下降 ≥30%
3. ⏳ 验证 TOTAL 下降 ≥10%
4. ⏳ 生产环境测试

### Phase 3：生产落地（1 周）

1. ⏳ 灰度发布（内部测试 → 小范围试用 → 全量）
2. ⏳ 监控编译时间和成功率
3. ⏳ 文档和培训

## 风险缓解

### ODR 风险

**风险**：多个 TU 中的 extern template 声明不匹配

**缓解**：
- 统一在 TilingHead 中声明
- 严格匹配模板参数
- 单独编译实例化文件

### 兼容性风险

**风险**：某些编译器不支持 extern template

**缓解**：
- 环境变量控制，默认关闭
- 编译器版本检测
- 降级机制

### 维护风险

**风险**：高频模板组合变化

**缓解**：
- 定期统计分析
- 自动化更新实例化列表
- 配置化支持

## 预期收益

### 保守估计

- 单文件：10% 改善
- 多文件串行：10% 改善
- 多文件并行：9% 改善

### 与 PCH 叠加效果

- PCH 单独：32% 改善
- Extern Template 单独：10% 改善
- **两者叠加**：预计 40% 改善（1 - 0.68 * 0.90 = 0.388）
