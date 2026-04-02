# 任务完成检查清单（GE）

## 代码变更后必做
1. 对改动代码做格式化（至少改动文件范围）
   - `bash scripts/format/ge_format.sh -c`
2. 执行格式检查
   - `bash scripts/check_clang_format.sh -c`（或 `-a`）
3. 编译受影响模块（必要时全量）
   - 例如：`bash build.sh --ge_compiler` / `bash build.sh --ge_executor` / `bash build.sh`
4. 运行受影响测试（优先目标化 UT/ST）
   - 例如：`bash tests/run_test.sh --ut=<TARGET>` 或 `--st=<TARGET>`
5. 若任务要求覆盖率，附加 `-c` 并检查 `cov/` 输出

## 提交 PR 前
1. 确认变更符合 Google 风格及仓库命名/注释要求
2. 对非简单 bug 修复确认已完成 Issue 方案讨论（若适用）
3. 清理无效提交，整理 commit 历史
4. commit message 使用 `<type>: <summary>`
5. PR 描述按模板完整填写：背景、目的、方案、验证结果

## 常见清理
- UT/ST 构建与覆盖率产物清理：
  - `rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/`

## 注意事项
- 若环境或依赖异常，先执行 `bash scripts/check_env.sh` 再排查构建/测试失败原因。
- 样例运行需要额外满足 NPU 驱动/固件与 CANN ops 条件。