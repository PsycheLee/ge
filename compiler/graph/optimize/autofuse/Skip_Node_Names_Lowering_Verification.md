# Skip Node Names Lowering Feature - 需求实现与验证

## 需求概述

实现通过环境变量 `AUTOFUSE_DFX_FLAGS` 中的 `--skip_node_names_cfg` 参数来控制特定节点跳过lowering过程。

## 功能描述

### 环境变量配置

```bash
export AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=./skip_node_names.ini"
```

### 配置文件格式

配置文件支持INI格式，包含两个可选的section：

```ini
[ByNodeType]
Concat
ReduceSum
Add

[ByNodeName]
emb_gather1
flash_concat2
special_layer_1
```

**说明：**
- `[ByNodeType]`：指定要跳过的节点类型
- `[ByNodeName]`：指定要跳过的节点名称
- 两个section都是可选的，可以只存在一个
- 支持相对路径和绝对路径
- 支持注释行（以`#`开头）
- 每行一个节点类型或名称

## 代码修改

### 1. auto_fuse_config.h

**新增功能：**

1. **Trim函数**：去除字符串首尾空白字符
```cpp
inline void Trim(std::string &str) {
  str.erase(0, str.find_first_not_of(" \t\r\n"));
  str.erase(str.find_last_not_of(" \t\r\n") + 1);
}
```

2. **ParseSkipNodeNamesConfig函数**：解析INI配置文件
```cpp
inline void ParseSkipNodeNamesConfig(const std::string &config_path, 
                                    std::unordered_set<std::string> &skip_node_types,
                                    std::unordered_set<std::string> &skip_node_names);
```

3. **LoweringStrategyConfig结构体扩展**：添加跳过节点配置
```cpp
struct LoweringStrategyConfig {
  // ... 原有成员 ...
  std::unordered_set<std::string> skip_node_types;     // 需要跳过lowering的节点类型
  std::unordered_set<std::string> skip_node_names;     // 需要跳过lowering的节点名称
};
```

4. **UpdateAutoFuseDfxConfigByEnv函数扩展**：解析环境变量并加载配置
```cpp
void UpdateAutoFuseDfxConfigByEnv() {
  // ... 原有代码 ...
  
  auto skip_node_names_cfg = all_flags.find("--skip_node_names_cfg");
  if (skip_node_names_cfg != all_flags.end()) {
    ParseSkipNodeNamesConfig(skip_node_names_cfg->second, 
                                 this->lowering_strategy_config_.skip_node_types,
                                 this->lowering_strategy_config_.skip_node_names);
  }
}
```

### 2. lowerings.cpp

**修改IsNodeShouldLowering函数：**

在现有的skip检查之后，添加新的跳过逻辑：

```cpp
bool IsNodeShouldLowering(const NodePtr &node) {
  // ... 原有检查 ...
  
  // 新增：检查节点类型是否在跳过列表中
  const auto &skip_node_types = AutoFuseConfig::LoweringConfig().skip_node_types;
  const auto &skip_node_names = AutoFuseConfig::LoweringConfig().skip_node_names;
  
  if (!skip_node_types.empty() && skip_node_types.find(node->GetType()) != skip_node_types.end()) {
    GELOGI("Skip lowering node %s, because node type %s is in skip list", 
             node->GetName().c_str(), node->GetType().c_str());
    return false;
  }
  
  // 新增：检查节点名称是否在跳过列表中
  if (!skip_node_names.empty() && skip_node_names.find(node->GetName()) != skip_node_names.end()) {
    GELOGI("Skip lowering node %s, because node name is in skip list", node->GetName().c_str());
    return false;
  }
  
  // ... 原有代码 ...
}
```

## 验证方案

### 1. 单元测试

#### 测试用例1：基本功能测试

**测试文件：** `tests/autofuse/ut/autofuse/skip_node_names_unittest.cpp`

```cpp
#include "autofuse/utils/auto_fuse_config.h"
#include <gtest/gtest.h>

namespace ge {
namespace autofuse {

TEST(SkipNodeNamesTest, ParseConfigWithBothSections) {
  std::unordered_set<std::string> skip_types;
  std::unordered_set<std::string> skip_names;
  
  ParseSkipNodeNamesConfig("./test_config.ini", skip_types, skip_names);
  
  EXPECT_EQ(skip_types.size(), 3U);
  EXPECT_TRUE(skip_types.count("Concat"));
  EXPECT_TRUE(skip_types.count("ReduceSum"));
  EXPECT_TRUE(skip_types.count("Add"));
  
  EXPECT_EQ(skip_names.size(), 3U);
  EXPECT_TRUE(skip_names.count("emb_gather1"));
  EXPECT_TRUE(skip_names.count("flash_concat2"));
  EXPECT_TRUE(skip_names.count("special_layer_1"));
}

TEST(SkipNodeNamesTest, ParseConfigOnlyTypes) {
  std::unordered_set<std::string> skip_types;
  std::unordered_set<std::string> skip_names;
  
  ParseSkipNodeNamesConfig("./test_only_types.ini", skip_types, skip_names);
  
  EXPECT_EQ(skip_types.size(), 2U);
  EXPECT_EQ(skip_names.size(), 0U);
}

TEST(SkipNodeNamesTest, ParseConfigWithComments) {
  std::unordered_set<std::string> skip_types;
  std::unordered_set<std::string> skip_names;
  
  ParseSkipNodeNamesConfig("./test_with_comments.ini", skip_types, skip_names);
  
  EXPECT_EQ(skip_types.size(), 1U);
  EXPECT_TRUE(skip_types.count("Concat"));
}

TEST(SkipNodeNamesTest, TrimFunction) {
  std::string test1 = "  hello  ";
  Trim(test1);
  EXPECT_EQ(test1, "hello");
  
  std::string test2 = "\tworld\n";
  Trim(test2);
  EXPECT_EQ(test2, "world");
}

} // namespace autofuse
} // namespace ge
```

### 2. 集成测试

#### 测试用例2：Lowering功能测试

**测试场景：**
1. 创建包含Concat和Add节点的计算图
2. 设置环境变量跳过Concat类型
3. 执行lowering
4. 验证Concat节点被跳过，Add节点正常lowering

**测试代码：**
```cpp
TEST_F(LoweringTest, SkipNodeType) {
  auto graph = CreateTestGraph();
  
  // 设置环境变量
  setenv("AUTOFUSE_DFX_FLAGS", "--skip_node_names_cfg=./skip_concat.ini", 1);
  
  // 重新初始化配置
  AutoFuseConfig::MutableConfig();
  
  // 执行lowering
  auto status = LoweringManager::LoweringGraph(graph);
  EXPECT_EQ(status, GRAPH_SUCCESS);
  
  // 验证结果
  auto concat_node = graph->FindNode("concat_node");
  auto add_node = graph->FindNode("add_node");
  
  // Concat应该被跳过，仍然是原始节点
  EXPECT_EQ(concat_node->GetType(), "Concat");
  
  // Add应该被lowering为AscBackend
  EXPECT_EQ(add_node->GetType(), "AscBackend");
  
  // 清理环境变量
  unsetenv("AUTOFUSE_DFX_FLAGS");
}
```

### 3. 手动测试

#### 测试步骤1：创建测试配置文件

**文件：** `skip_test.ini`
```ini
[ByNodeType]
Concat

[ByNodeName]
test_concat_1
```

#### 测试步骤2：运行测试用例

```bash
# 设置环境变量
export AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=./skip_test.ini"

# 运行autofuse测试
./build/tests/autofuse/ut/autofuse/autofuse_unittest

# 查看日志输出
# 应该看到类似以下日志：
# "Skip lowering node concat_node, because node type Concat is in skip list"
# "Skip lowering node test_concat_1, because node name is in skip list"
```

#### 测试步骤3：使用实际模型测试

```bash
# 1. 创建包含concat节点的模型
python3 create_concat_model.py

# 2. 设置环境变量跳过特定concat节点
export AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=./skip_specific_concat.ini"

# 3. 编译模型
python3 compile_model.py

# 4. 检查dump图
# 被跳过的节点应该保持为原始Concat类型
# 其他节点应该正常lowering为AscBackend
```

### 4. 边界测试

#### 测试用例3：边界条件测试

**测试场景：**

1. **空配置文件**
   - 文件存在但内容为空
   - 预期：不跳过任何节点

2. **不存在的配置文件**
   - 配置文件路径不存在
   - 预期：打印警告日志，不跳过任何节点

3. **只有注释的配置文件**
   - 文件只包含注释行
   - 预期：不跳过任何节点

4. **相对路径和绝对路径**
   - 测试相对路径：`./config.ini`
   - 测试绝对路径：`/full/path/config.ini`
   - 预期：都能正确加载

5. **重复的节点类型或名称**
   - 配置文件中有重复项
   - 预期：自动去重（使用unordered_set）

## 日志验证

### 成功日志

```
[INFO] Loaded skip node config from ./skip_node_names.ini, skip types: 3, skip names: 3
[INFO] Skip lowering node concat_node, because node type Concat is in skip list
[INFO] Fallback lowering for node concat_node, type Concat, as: This node should not lowering, or not register lowering func, or unable to imply lowering
[INFO] Skip lowering node emb_gather1, because node name is in skip list
```

### 错误日志

```
[WARN] Failed to open skip node names config file: /nonexistent/path/config.ini
```

## 性能验证

### 测试用例4：性能影响测试

**测试目的：**验证跳过节点功能不会显著影响性能

**测试方法：**
1. 使用大型模型（如ResNet50）
2. 对比启用和禁用跳过功能的编译时间
3. 预期：性能差异小于5%

**测试命令：**
```bash
# 不使用跳过功能
time python3 compile_model.py > baseline.log 2>&1

# 使用跳过功能（空配置）
export AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=./empty.ini"
time python3 compile_model.py > with_skip.log 2>&1

# 对比编译时间
```

## 文档验证

### 检查点

1. **代码注释完整性**
   - 所有新增函数都有详细注释
   - 关键逻辑有行内注释

2. **日志信息清晰**
   - 跳过节点时有明确的日志说明
   - 配置加载有统计信息

3. **错误处理完善**
   - 文件不存在有警告
   - 格式错误有提示

## 回归测试

### 测试用例5：功能回归测试

**测试目的：**确保新功能不影响现有功能

**测试场景：**
1. 不设置环境变量时，所有节点正常lowering
2. 设置其他AUTOFUSE_DFX_FLAGS参数时，功能正常
3. 现有的skip机制（如super_kernel_scope）仍然有效

**测试代码：**
```cpp
TEST(RegressionTest, ExistingSkipMechanismsStillWork) {
  auto graph = CreateTestGraph();
  
  // 测试原有的super_kernel_scope机制
  auto node = graph->FindNode("test_node");
  AttrUtils::SetStr(node->GetOpDesc(), "_super_kernel_scope", "test_scope");
  
  EXPECT_FALSE(IsNodeShouldLowering(node));
}
```

## 总结

### 验证清单

- [ ] 单元测试通过
- [ ] 集成测试通过
- [ ] 手动测试通过
- [ ] 边界测试通过
- [ ] 性能测试通过
- [ ] 日志验证通过
- [ ] 文档验证通过
- [ ] 回归测试通过

### 预期结果

1. 功能正确性：能够正确解析配置文件并跳过指定节点
2. 性能无影响：不显著影响编译性能
3. 向后兼容：不影响现有功能
4. 用户体验：日志清晰，错误处理完善
5. 代码质量：代码风格一致，注释完整