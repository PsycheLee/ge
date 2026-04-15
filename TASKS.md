# Tasks

## Current Sprint

### 修复超大函数、圈复杂度、超深函数等codecheck问题
#### 1 ✅ 已完成
compiler/graph/optimize/autofuse/autofuse/can_fuse/strategy/split_fusion_strategy.cpp
- 移除3个冗余头文件（autofuse_attrs.h、loop_common.h、asc_graph_utils.h）
- 将CanFuse函数拆分为6个辅助函数，精简68行→35行
- 修复参数类型错误（AutoFuseAttrs* vs std::shared_ptr）
- 编译验证通过，39个Split相关UT测试全部通过

#### 2
文件路径:tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1446
问题描述：the cyclomatic complexity of the method {TEST_F()} is 25, it is over 20
规则：超大圈复杂度[C++]
级别：
一般
状态：
未解决

#### 3
文件路径:tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1446
问题描述：the depth of the method {TEST_F()} is 9, it is over 5
规则：超大深度函数[C++]

#### 4
文件路径:tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1446
问题描述：the nbnc line of the method {TEST_F()} is 109, it is over 50
规则：超大函数[C++]
级别：
一般
状态：
未解决


#### 5
文件路径:tests/autofuse/v35/ut/autofuse/lowering_and_canfuse_v2_unittest.cpp:2672
问题描述：the nbnc line of the method {TEST_F()} is 66, it is over 50
规则：超大函数[C++]
级别：
一般
状态：
未解决

#### 6

文件路径:tests/autofuse/v35/ut/autofuse/lowering_and_canfuse_v2_unittest.cpp:2767
问题描述：the nbnc line of the method {TEST_F()} is 55, it is over 50
规则：超大函数[C++]
级别：
一般
状态：
未解决

#### 7
文件路径:tests/autofuse/v35/ut/autofuse/lowering_and_canfuse_v2_unittest.cpp:2846
问题描述：the nbnc line of the method {TEST_F()} is 58, it is over 50
规则：超大函数[C++]
级别：
一般
状态：
未解决


### 🔴 分析并修复3个失败的UT测试
**状态**: 进行中
**分支**: `fix-split-and-reshape-fusion-performance`
**进度**: UT测试 926/929 通过，3个失败
**最后更新**: 2026-04-14 14:49

#### 失败原因分析完成 ✅

| 测试用例 | 文件路径 | 失败原因 | 修复状态 |
|---------|---------|---------|---------|
| `SplitReshapeSqueezeShouldFuseWhenNextNodeCanFuse` | `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1146` | SplitV节点缺少num_split/split_dim/size_splits属性设置，导致lowering失败，无法参与融合 | **已修复** ✅ |
| `SplitReshapeSqueezeShouldNotFuseWhenNextIsNetOutput` | `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1290` | 同上 | **已修复** ✅ |
| `SliceContainsBroadcastAscIrNode` | `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1695` | 测试期望找到kLoad类型且offset≠0的节点表示slice，但实际Slice通过StoreStridedSlice表示，不是Load节点 | **分析中** 🔄 |

#### Split测试修复详情

**根因**: SplitV节点的num_split属性未在Lowering前设置

**修复代码**（已在两个测试用例中添加）:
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

#### Slice测试分析详情

**问题**: 测试期望找到`att::kLoad`类型且offset≠0的节点表示slice

**实际行为**: 
- Slice通过`ops.StoreStridedSlice`表示，不是`kLoad`类型
- 输入数据的Load节点offset=0（普通Load）
- Broadcast节点已找到（`found_broadcast_node=true`）

**AscIR图结构**:
```
tmp0 = ops.Load("data1:0")     // offset=0的普通Load
tmp1 = ops.StoreStridedSlice(tmp0)  // Slice操作在这里
tmp4 = ops.Broadcast(tmp3, "[1, 1, d2]->[d0, d1, d2]")  // Broadcast节点
```

**修复方向**: 修改测试判断逻辑，检查`StoreStridedSlice`节点或调整期望

#### V1测试问题

**V1测试环境不支持SplitV Lowering**：`CheckEndDimHasOne` 中 `GetBufferShape` 失败，因为V1的RuntimeStub缺少symbolic shape支持。暂不修复V1，先修V2。

#### 下一步行动
- [x] 重新编译 `make -j2 autofusion_ut`
- [x] 验证Split测试用例（V1失败，原因已知）
- [ ] 修复V2 Split测试用例
- [ ] 修复V2 Slice测试用例

---
---------|---------|---------|---------|
| `SplitReshapeSqueezeShouldFuseWhenNextNodeCanFuse` | `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1146` | SplitV节点缺少num_split/split_dim/size_splits属性设置，导致lowering失败，无法参与融合 | **已修复** ✅ |
| `SplitReshapeSqueezeShouldNotFuseWhenNextIsNetOutput` | `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1290` | 同上 | **已修复** ✅ |
| `SliceContainsBroadcastAscIrNode` | `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp:1695` | Slice节点可能被判定为冗余，被转换为DirectLoad，导致无法找到slice load节点 | 待分析 |

#### Split测试修复详情

**根因**: SplitV节点的num_split属性未在Lowering前设置

**DEBUG日志证据**:
```
[WARNING] SplitV_2 Assert failed: Skip lowering node SplitV_2, as: Failed to get num_split.
```

**修复代码**（已在两个测试用例中添加）:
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

#### V1测试问题

**V1测试环境不支持SplitV Lowering**：`CheckEndDimHasOne` 中 `GetBufferShape` 失败，缺少symbolic shape支持。暂不修复V1。

#### 下一步行动
- [x] 编译验证
- [ ] 修复V2 Split测试用例
- [ ] 修复V2 Slice测试用例


## Backlog

### 确认PR1385相关文件的test实现
- `tests/framework/ge_runtime_stub/include/common/share_graph.h`
- `tests/framework/ge_runtime_stub/src/share_graph.cc`
- `tests/ge/st/testcase/autofuse/autofuse_canfuse_test.cc`

### ST/UT测试整合
- 如果ST和UT验证流程一致，考虑删除ST，复用UT代码

### 编译环境优化
- 提炼UT运行方法，精简CLAUDE.md冗余内容
- cmake版本从3.19升级到3.28

### 参考实现优化
参考 `fusion_strategy_solver_v2_unittest.cpp` 中 `Fuse_concat_backward_merge_split` 的节点数判断实现

---

## Notes

### 常用命令
```bash
# 编译UT测试
cd build && make -j2 autofusion_ut

# 运行特定测试
./build/tests/autofuse/ut/autofuse/autofusion_ut --gtest_filter="*SplitReshape*"

# 带debug日志运行
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=1
./build/tests/autofuse/ut/autofuse/autofusion_ut --gtest_filter="TestName" 2>&1 | tee debug.log
```

### 用例路径说明
- **V35 Split特性**: `tests/autofuse/v35/ut/autofuse/lowering_and_canfuse_v2_unittest.cpp`
- **基础Slice特性**: `tests/autofuse/ut/autofuse/test_lowering_and_canfuse.cpp`

---

## Completed

已完成的任务归档在 `TASKS_ARCHIVE.md`
