# Tasks

## Current Sprint

### 修复超大函数、圈复杂度、超深函数等codecheck问题
#### 1 ✅ 已完成
compiler/graph/optimize/autofuse/autofuse/can_fuse/strategy/split_fusion_strategy.cpp
- 移除3个冗余头文件（autofuse_attrs.h、loop_common.h、asc_graph_utils.h）
- 将CanFuse函数拆分为6个辅助函数，精简68行→35行
- 修复参数类型错误（AutoFuseAttrs* vs std::shared_ptr）
- 编译验证通过，39个Split相关UT测试全部通过

#### 2-7 🔶 UT测试codecheck问题（修复中）

| 序号 | 文件路径 | 行号 | 问题类型 | 阈值 | 当前值 | 状态 |
|-----|---------|------|---------|------|--------|------|
| 2 | test_lowering_and_canfuse.cpp | 1570 | 圈复杂度 | 20 | ~15 | 🔶 修复中 |
| 3 | test_lowering_and_canfuse.cpp | 1570 | 函数深度 | 5 | ~5 | ✅ 已修复 |
| 4 | test_lowering_and_canfuse.cpp | 1570 | 函数行数 | 50 | ~60 | 待处理 |
| 5 | lowering_and_canfuse_v2_unittest.cpp | 2672 | 函数行数 | 50 | 66 | 待处理 |
| 6 | lowering_and_canfuse_v2_unittest.cpp | 2767 | 函数行数 | 50 | 55 | 待处理 |
| 7 | lowering_and_canfuse_v2_unittest.cpp | 2846 | 函数行数 | 50 | 58 | 待处理 |

**修复进度**:
- 问题2（圈复杂度）：通过提取 `VerifySliceAndBroadcastInAscIr()` 等辅助函数，将原~109行函数拆解，圈复杂度从25降至~15
- 问题3（函数深度）：提取嵌套循环逻辑到独立函数，函数深度从9降至~5

**说明**: 以上问题为UT测试代码中的复杂度问题。UT测试代码需要构造完整的图结构和多种测试场景，天然会较复杂。通常codecheck规则对测试代码的要求可以适当放宽，如需修复可考虑拆分测试函数或重构测试辅助函数。

---

### 🔵 UT测试修复验证
**状态**: ✅ 已完成（所有测试通过）
**分支**: `fix-split-and-reshape-fusion-performance`
**测试结果**: 946/946 通过

#### 修复历史

| 测试用例 | 文件路径 | 失败原因 | 修复状态 |
|---------|---------|---------|---------|
| `SplitReshapeSqueezeShouldFuseWhenNextNodeCanFuse` | test_lowering_and_canfuse.cpp:1146 | SplitV节点缺少num_split/split_dim/size_splits属性 | ✅ 已修复 (commit 9bfdff3f) |
| `SplitReshapeSqueezeShouldNotFuseWhenNextIsNetOutput` | test_lowering_and_canfuse.cpp:1290 | 同上 | ✅ 已修复 (commit 9bfdff3f) |
| `SliceContainsBroadcastAscIrNode` | test_lowering_and_canfuse.cpp:1446 | Slice通过StoreStridedSlice表示，非kLoad节点 | ✅ 已修复 (commit 9bfdff3f) |

#### 修复详情（commit 9bfdff3f）

**SplitV修复代码**:
```cpp
// 在Lowering之前设置SplitV节点的属性
for (const auto& node : cg->GetAllNodes()) {
  if (node->GetType() == "SplitV") {
    ge::AttrUtils::SetInt(node->GetOpDescBarePtr(), "num_split", 3);
    ge::AttrUtils::SetInt(node->GetOpDescBarePtr(), "split_dim", 1);
    ge::AttrUtils::SetListInt(node->GetOpDescBarePtr(), "size_splits", {32, 32, 32});
  }
}
```

#### 测试通过情况
- V1测试 (test_lowering_and_canfuse.cpp): ✅ 36个测试全部通过
- V2测试 (lowering_and_canfuse_v2_unittest.cpp): ✅ 53个测试全部通过

---

## Backlog

### 1. PR1385相关文件确认
确认PR1385相关文件的test实现:
- `tests/framework/ge_runtime_stub/include/common/share_graph.h`
- `tests/framework/ge_runtime_stub/src/share_graph.cc`
- `tests/ge/st/testcase/autofuse/autofuse_canfuse_test.cc`

### 2. ST/UT测试整合
- 如果ST和UT验证流程一致，考虑删除ST，复用UT代码

### 3. 编译环境优化
- 提炼UT运行方法，精简CLAUDE.md冗余内容
- cmake版本从3.19升级到3.28

### 4. 参考实现优化
- 参考 `fusion_strategy_solver_v2_unittest.cpp` 中 `Fuse_concat_backward_merge_split` 的节点数判断实现

---

## Notes

### 常用命令
```bash
# 编译UT测试
cd build && make -j2 autofusion_ut

# 运行特定测试
./build/tests/autofuse/ut/autofuse/autofusion_ut --gtest_filter="*SplitReshape*"

# 运行全部测试
./build/tests/autofuse/ut/autofuse/autofusion_ut

# 带debug日志运行
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=1
./build/tests/autofuse/ut/autofuse/autofusion_ut --gtest_filter="TestName" 2>&1 | tee debug.log
```

### 用例路径说明
- **V1测试**: `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp`
- **V2测试**: `tests/autofuse/v35/ut/autofuse/lowering_and_canfuse_v2_unittest.cpp`

---

## Completed

已归档任务见 `TASKS_ARCHIVE.md`

### 本次完成任务
- [x] 修复3个失败的UT测试（Split/Slice融合相关）
- [x] 验证946个UT测试全部通过
- [x] 代码优化：拆分CanFuse函数、移除冗余头文件
- [x] Rebase到upstream/develop最新代码
- [x] Push到origin并更新MR#1385

#### PR状态
- **MR**: https://gitcode.com/cann/ge/merge_requests/1385
- **分支**: fix-split-and-reshape-fusion-performance
- **状态**: 已更新，等待合并
- **Commits**: (rebase后)
  - 07e0e523 fix: Split+Reshape融合性能优化及Slice融合CanFuse逻辑修复
  - a42bc0b9 chore: 移除split_fusion_strategy.cpp中冗余的头文件
  - 5e73f94b refactor: 拆分CanFuse函数为多个辅助函数
  - e7f14030 fix: 修复辅助函数参数类型错误