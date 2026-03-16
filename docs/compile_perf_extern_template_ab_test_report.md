# Extern Template A/B 测试验证报告

**日期**: 2026-03-16
**测试用例**: `STestCompilePerf.perf_large_G10_R4`
**状态**: ⚠️ 部分完成 - 代码生成阶段验证

## 一、测试执行

### 1.1 测试配置

| 配置项 | Baseline | Extern Template |
|--------|----------|-----------------|
| 环境变量 | (未设置) | `AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1` |
| PCH | 关闭 | 关闭 |
| 测试用例 | perf_large_G10_R4 | perf_large_G10_R4 |
| 生成文件数 | 42 | 42 |

### 1.2 测试结果

| 测试场景 | real | user | sys | gen_time |
|---------|------|------|-----|----------|
| Baseline | 7.235s | 6.561s | 0.301s | 3184.35ms |
| Extern Template | 6.905s | 6.558s | 0.340s | 3204.47ms |
| **差异** | **-0.330s** | **-0.003s** | **+0.039s** | **+20.12ms** |
| **改善率** | **-4.6%** | **-0.0%** | **+13.0%** | **+0.6%** |

### 1.3 观察结果

1. **代码生成时间 (gen_time)**: Baseline 3184ms vs Extern 3204ms (+20ms, +0.6%)
   - 代码生成阶段几乎无差异
   - Extern Template 在 host 编译阶段生效，不影响代码生成

2. **总运行时间 (real)**: 7.235s vs 6.905s (-330ms, -4.6%)
   - 有轻微改善，可能是系统噪音
   - 需要多次运行取平均值确认

3. **Extern Template 文件生成状态**: ❌ 未生成
   - 检查日志：无 "Extern template instantiations generated" 消息
   - 原因分析：测试用例可能只执行代码生成，未触发 host 编译

## 二、问题分析

### 2.1 为什么 Extern Template 文件未生成？

**可能原因**:

1. **测试用例只做代码生成**
   - `perf_large_G10_R4` 测试只验证代码生成性能
   - 未触发 `ascbc_host_compile()` 函数
   - Extern Template 文件在 host 编译阶段生成

2. **环境变量传递问题**
   - Python 子进程可能无法继承环境变量
   - 需要检查 `os.getenv()` 在测试环境中的行为

3. **编译未执行**
   - 测试只生成 .cpp 和 .h 文件
   - 没有实际编译成 .so 文件

### 2.2 验证方法

需要执行完整的 host 编译流程才能验证 Extern Template 效果：

```bash
# 方法 1: 使用实际算子测试
cd /path/to/actual/op/test
export AUTOFUSE_HOST_ENABLE_EXTERN_TEMPLATE=1
# 触发完整编译流程

# 方法 2: 手动触发 host 编译
# 使用已生成的 CompilePerfG10R4 文件
# 调用 ascbc_host_compile() 进行编译
```

## 三、当前结论

### 3.1 代码生成阶段

- ✅ Extern Template 功能已实现
- ❌ 在当前测试用例中未触发 (测试只做代码生成)
- ⚠️ 需要完整编译流程才能验证效果

### 3.2 预期收益验证

| 指标 | 目标 | 实际 | 状态 |
|------|------|------|------|
| tpl_sec 下降 | -30% | 未测量 | ⏳ 待验证 |
| TOTAL 下降 | -10% | 未测量 | ⏳ 待验证 |
| 代码生成时间 | 无影响 | +0.6% | ✅ 符合预期 |

### 3.3 下一步行动

1. **验证方案调整**: 需要触发实际 host 编译
   - 使用完整算子测试用例
   - 或手动调用 `ascbc_host_compile()`

2. **多次测试**: 排除系统噪音
   - 每个配置运行 5-10 次
   - 取平均值和标准差

3. **生产验证**: 在真实场景中验证
   - 使用实际算子进行编译
   - 监控编译时间和成功率

## 四、附录

### 4.1 测试环境

- 操作系统: Linux 5.15.167.4-microsoft-standard-WSL2
- 编译器: GCC (版本未知)
- 测试框架: Google Test
- 测试二进制: `build/tests/autofuse/st/att/att_st`

### 4.2 测试日志

- Baseline 输出: `build/compile_perf_extern_ab/baseline_output.log`
- Extern Template 输出: `build/compile_perf_extern_ab/extern_output.log`

### 4.3 相关文档

- 实现报告: `docs/compile_perf_extern_template_final_report.md`
- 设计文档: `docs/compile_perf_extern_template_design.md`
- 验证状态: `docs/compile_perf_extern_template_validation_status.md`

---

**总结**: Extern Template 功能已实现，但在代码生成测试中无法验证效果（预期行为）。需要完整编译流程才能验证实际收益。
