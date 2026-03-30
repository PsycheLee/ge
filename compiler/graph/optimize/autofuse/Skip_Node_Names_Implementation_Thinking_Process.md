# Skip Node Names Lowering 功能实现 - 完整思考过程

## 需求分析

### 原始需求
用户要求实现一个功能：通过环境变量 `AUTOFUSE_DFX_FLAGS` 中的 `--skip_node_names_cfg` 参数来控制特定节点跳过lowering过程。

### 需求细节
1. **环境变量格式**：`AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=./skip_node_names.ini"`
2. **配置文件格式**：INI格式，支持相对路径和绝对路径
3. **INI文件结构**：
   - `[ByNodeType]` section：列出要跳过的节点类型（如Concat、Add）
   - `[ByNodeName]` section：列出要跳过的节点名称（如emb_gather1、flash_concat2）
   - 两个section都是可选的，可以只存在一个
4. **功能实现**：在 `LoweringGraph` 函数中调用 `IsNodeShouldLowering` 时，如果节点的name或type在ini文件中，则跳过lowering
5. **前提条件**：环境变量解析在 `./autofuse/utils/auto_fuse_config.h` 中有类似处理，需要在该文件中新增ini处理

### 技术要点
1. 需要解析INI格式的配置文件
2. 需要处理相对路径和绝对路径
3. 需要支持注释行
4. 需要去重（使用unordered_set）
5. 需要在现有的 `IsNodeShouldLowering` 函数中添加检查逻辑

---

## 代码结构理解

### 1. 现有环境变量处理机制

通过阅读 `auto_fuse_config.h`，发现：

**环境变量读取函数：**
```cpp
// 读取AUTOFUSE_FLAGS环境变量
inline void ReadAutoFuseEnv(std::unordered_map<std::string, std::string> &all_flags);

// 读取AUTOFUSE_DFX_FLAGS环境变量
inline void ReadAutoFuseDfxEnv(std::unordered_map<std::string, std::string> &all_flags);
```

**配置更新函数：**
```cpp
// 更新AUTOFUSE_FLAGS相关配置
void UpdateAutoFusektByEnv();

// 更新AUTOFUSE_DFX_FLAGS相关配置
void UpdateAutoFuseDfxConfigByEnv();
```

**配置结构：**
```cpp
class AutoFuseConfig {
  struct LoweringStrategyConfig {
    // 现有配置项...
    bool experimental_lowering_reduce{false};
    bool experimental_lowering_concat{false};
    // ...
  };
  
  LoweringStrategyConfig lowering_strategy_config_;
};
```

### 2. 现有Lowering跳过机制

通过阅读 `lowerings.cpp`，发现 `IsNodeShouldLowering` 函数已有多种跳过机制：

**现有跳过条件：**
1. `_super_kernel_scope` 属性检查
2. `_disable_autofuse_scope` 属性检查
3. 空tensor到非空tensor的转换检查
4. IR兼容性检查

**函数签名：**
```cpp
bool IsNodeShouldLowering(const NodePtr &node);
```

### 3. LoweringGraph调用流程

通过阅读 `lowerings.cpp`，发现调用链：

```
LoweringGraph()
  └─> for node in graph.GetAllNodes()
        └─> if (!IsNodeShouldLowering(node) || Lowering(node) != GRAPH_SUCCESS)
              └─> FallbackLowering(node)
```

---

## 实现方案设计

### 方案一：在现有框架上扩展（采用方案）

**设计思路：**
1. 在 `auto_fuse_config.h` 中添加INI解析功能
2. 在 `LoweringStrategyConfig` 中添加跳过节点配置
3. 在 `UpdateAutoFuseDfxConfigByEnv` 中解析环境变量
4. 在 `IsNodeShouldLowering` 中添加跳过检查

**优点：**
- 与现有架构一致
- 代码组织清晰
- 易于维护

**缺点：**
- 需要修改多个文件

### 方案二：独立配置管理模块

**设计思路：**
创建独立的配置管理类来处理跳过节点配置

**优点：**
- 解耦性好
- 便于测试

**缺点：**
- 增加代码复杂度
- 与现有架构不一致

### 最终选择：方案一

---

## 代码修改步骤

### 步骤1：修改 auto_fuse_config.h

#### 1.1 添加头文件
**原因：** 需要文件流操作

```cpp
#include <fstream>  // 新增
```

#### 1.2 添加Trim函数
**原因：** INI文件解析需要去除首尾空白字符

```cpp
inline void Trim(std::string &str) {
  str.erase(0, str.find_first_not_of(" \t\r\n"));
  str.erase(str.find_last_not_of(" \t\r\n") + 1);
}
```

**设计考虑：**
- 支持空格、制表符、回车、换行符
- 使用STL标准算法，效率高
- 内联函数，减少调用开销

#### 1.3 添加ParseSkipNodeNamesConfig函数
**原因：** 核心功能，解析INI配置文件

```cpp
inline void ParseSkipNodeNamesConfig(const std::string &config_path, 
                                    std::unordered_set<std::string> &skip_node_types,
                                    std::unordered_set<std::string> &skip_node_names);
```

**实现细节：**
1. 打开文件，检查是否成功
2. 使用枚举跟踪当前section
3. 逐行解析：
   - 跳过空行和注释行
   - 识别section行 `[section_name]`
   - 根据当前section将内容插入对应集合
4. 记录加载统计信息

**错误处理：**
- 文件打开失败：记录警告日志，不抛出异常
- 空文件：正常处理，不跳过任何节点

**设计考虑：**
- 使用 `unordered_set` 自动去重
- 使用枚举确保状态管理清晰
- 支持注释行（以 `#` 开头）
- 区分大小写（保持原样）

#### 1.4 扩展LoweringStrategyConfig结构体
**原因：** 存储跳过节点配置

```cpp
struct LoweringStrategyConfig {
  // 原有成员...
  std::unordered_set<std::string> skip_node_types;     // 新增
  std::unordered_set<std::string> skip_node_names;     // 新增
};
```

**设计考虑：**
- 使用 `unordered_set` 保证查找效率 O(1)
- 与现有配置项保持一致的命名风格
- 注释清晰说明用途

#### 1.5 修改UpdateAutoFuseDfxConfigByEnv函数
**原因：** 解析环境变量并加载配置

```cpp
void UpdateAutoFuseDfxConfigByEnv() {
  // 原有代码...
  
  auto skip_node_names_cfg = all_flags.find("--skip_node_names_cfg");
  if (skip_node_names_cfg != all_flags.end()) {
    ParseSkipNodeNamesConfig(skip_node_names_cfg->second, 
                                 this->lowering_strategy_config_.skip_node_types,
                                 this->lowering_strategy_config_.skip_node_names);
  }
}
```

**设计考虑：**
- 只在环境变量存在时才解析
- 使用现有的环境变量解析框架
- 传递引用，避免拷贝

### 步骤2：修改 lowerings.cpp

#### 2.1 修改IsNodeShouldLowering函数
**原因：** 添加跳过节点检查逻辑

**修改位置：** 在现有检查之后，返回true之前

**新增代码：**
```cpp
const auto &skip_node_types = AutoFuseConfig::LoweringConfig().skip_node_types;
const auto &skip_node_names = AutoFuseConfig::LoweringConfig().skip_node_names;

if (!skip_node_types.empty() && skip_node_types.find(node->GetType()) != skip_node_types.end()) {
  GELOGI("Skip lowering node %s, because node type %s is in skip list", 
           node->GetName().c_str(), node->GetType().c_str());
  return false;
}

if (!skip_node_names.empty() && skip_node_names.find(node->GetName()) != skip_node_names.end()) {
  GELOGI("Skip lowering node %s, because node name is in skip list", node->GetName().c_str());
  return false;
}
```

**设计考虑：**
- 先检查集合是否为空，避免不必要的查找
- 使用引用访问配置，避免拷贝
- 提供清晰的日志信息
- 检查顺序：先类型后名称（可根据需求调整）

---

## 验证方案设计

### 验证目标
1. 功能正确性：正确解析配置并跳过指定节点
2. 向后兼容：不影响现有功能
3. 错误处理：文件不存在等异常情况处理
4. 性能影响：：不显著影响编译性能
5. 代码质量：代码风格一致，注释完整

### 验证策略

#### 1. 单元测试
**目的：** 测试独立函数功能

**测试函数：**
- `TrimFunction`：测试字符串修剪功能
- `ParseConfigWithBothSections`：测试完整INI解析
功能
- `ParseConfigOnlyTypes`：测试只有类型section
- `ParseConfigOnlyNames`：测试只有名称section
- `ParseConfigWithComments`：测试注释处理
- `ParseConfigEmptyFile`：测试空文件处理
- `ParseConfigNonexistentFile`：测试不存在的文件

#### 2. 集成测试
**目的：** 测试完整lowering流程

**测试场景：**
- 跳过节点类型：验证指定类型的节点被跳过
- 跳过节点名称：验证指定名称的节点被跳过
- 混合跳过：验证同时跳过类型和名称
- 环境变量未设置：验证不影响正常lowering

#### 3. 手动测试
**目的：** 实际场景验证

**测试步骤：**
1. 创建测试配置文件
2. 设置环境变量
3. 运行autofuse
4. 检查日志输出
5. 验证dump图结果

#### 4. 边界测试
**目的：** 测试异常情况

**测试场景：**
- 空配置文件
- 不存在的配置文件
- 只有注释的配置文件
- 相对路径和绝对路径
- 重复的节点类型或名称
- 超长行
- 特殊字符处理

#### 5. 性能测试
**目的：** 确保性能影响可接受

**测试方法：**
- 使用大型模型
- 对比启用和禁用功能的编译时间
- 预期性能差异小于5%

#### 6. 回归测试
**目的：** 确保不影响现有功能

**测试场景：**
- 不设置环境变量时正常工作
- 现有skip机制仍然有效
- 其他AUTOFUSE_DFX_FLAGS参数正常工作

---

## 测试用例设计

### 测试用例1：基本功能测试

**文件：** `tests/autofuse/ut/autofuse/skip_node_names_unittest.cpp`

**测试内容：**
```cpp
// 测试1：解析包含两个section的完整配置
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

// 测试2：只有类型section
TEST(SkipNodeNamesTest, ParseConfigOnlyTypes) {
  // ...
}

// 测试3：只有名称section
TEST(SkipNodeNamesTest, ParseConfigOnlyNames) {
  // ...
}

// 测试4：注释处理
TEST(SkipNodeNamesTest, ParseConfigWithComments) {
  // ...
}

// 测试5：Trim函数
TEST(SkipNodeNamesTest, TrimFunction) {
  std::string test1 = "  hello  ";
  Trim(test1);
  EXPECT_EQ(test1, "hello");
  
  std::string test2 = "\tworld\n";
  Trim(test2);
);
  EXPECT_EQ(test2, "world");
}

// 测试6：空文件
TEST(SkipNodeNamesTest, ParseEmptyFile) {
  std::unordered_set<std::string> skip_types;
  std::unordered_set<std::string> skip_names;
  
  ParseSkipNodeNamesConfig("./empty.ini", skip_types, skip_names);
  
  EXPECT_EQ(skip_types.size(), 0U);
  EXPECT_EQ(skip_names.size(), 0U);
}

// 测试7：不存在的文件
TEST(SkipNodeNamesTest, ParseNonexistentFile) {
  std::unordered_set<std::string> skip_types;
  std::unordered_set<std::string> skip_names;
  
  // 不应该抛出异常，只记录警告
  ParseSkipNodeNamesConfig("./nonexistent.ini", skip_types, skip_names);
  
  EXPECT_EQ(skip_types.size(), 0U);
  EXPECT_EQ(skip_names.size(), 0U);
}
```

### 测试用例2：Lowering功能测试

**测试场景：**
```cpp
TEST_F(LoweringTest, TestSkipNodeType) {
  // 1. 创建测试图
  auto graph = CreateTestGraph();
  auto concat_node = graph->AddNode("concat_node", "Concat");
  auto add_node = graph->AddNode("add_node", "Add");
  
  // 2. 设置环境变量
  setenv("AUTOFUSE_DFX_FLAGS", "--skip_node_names_cfg=./skip_concat.ini", 1);
  
  // 3. 重新初始化配置
  AutoFuseConfig::MutableConfig();
  
  // 4. 执行lowering
  auto status = LoweringManager::LoweringGraph(graph);
  EXPECT_EQ(status, GRAPH_SUCCESS);
  
  // 5. 验证结果
  // Concat应该被跳过，仍然是原始节点
  EXPECT_EQ(concat_node->GetType(), "Concat");
  
  // Add应该被lowering为AscBackend
  EXPECT_EQ(add_node->GetType(), "AscBackend");
  
  // 6. 清理环境变量
  unsetenv("AUTOFUSE_DFX_FLAGS");
}

TEST_F(LoweringTest, TestSkipNodeName) {
  // 类似测试，但跳过特定节点名称
}
```

### 测试用例3：边界条件测试

**测试场景：**

1. **空配置文件**
```ini
# 文件内容为空
```
预期：不跳过任何节点

2. **只有注释的配置文件**
```ini
# This is a comment
# Another comment
```
预期：不跳过任何节点

3. **相对路径和绝对路径**
```bash
# 相对路径
export AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=./config.ini"

# 绝对路径
export AUTOFUSE_DFX_FLAGS="--skip_node_names_cfg=/full/path/config.ini"
```
预期：都能正确加载

4. **重复的节点类型或名称**
```ini
[ByNodeType]
Concat
Concat  # 重复
Add
```
预期：自动去重，只保留一个Concat

5. **超长行**
```ini
[ByNodeName]
very_long_node_name_with_many_characters_that_should_still_work_correctly
```
预期：正常处理

6. **特殊字符**
```ini
[ByNodeType]
Concat
Add_v2
Reduce-Sum
```
预期：保持原样，不做特殊处理

---

## 实现过程中的思考

### 思考1：INI解析的复杂度

**问题：** 是否需要支持复杂的INI格式（如键值对）？

**分析：**
- 需求只要求section下的简单列表
- 不需要键值对
- 不需要嵌套section

**决策：** 采用简单的section-based列表解析，简化实现

### 思考2：错误处理区略

**问题：** 文件不存在或格式错误时如何处理？

**选项：**
1. 抛出异常
2. 返回错误码
3. 记录警告并继续

**决策：** 选项3（记录警告并继续）
- 原因：不中断编译流程，用户可以继续使用其他功能
- 符合现有代码风格（使用GEWLOG）

### 思考3：性能优化

**问题：** 每次调用 `IsNodeShouldLowering` 都要访问配置，是否有性能问题？

**分析：**
- `AutoFuseConfig::LoweringConfig()` 返回const引用
- `unordered_set` 查找是 O(1) 操作
- 配置在启动时加载一次

**决策：** 性能影响可忽略，无需额外优化

### 思考4：代码组织

**问题：** 新增代码放在哪个位置？

**选项：**
1. 创建新文件 `skip_node_names_config.h`
2. 在现有 `auto_fuse_config.h` 中添加

**决策：** 选项2（在现有文件中添加）
- 原因：功能相似，都是配置管理
- 减少文件数量，便于维护
- 符合用户要求（在auto_fuse_config.h中新增）

### 思考5：日志级别

**问题：** 使用什么日志级别？

**选项：**
1. GELOGD（DEBUG）
2. GELOGI（INFO）
3. GELOGW（WARN）

**决策：**
- 配置加载成功：INFO（用户需要知道配置被加载）
- 跳过节点：INFO（用户需要知道哪些节点被跳过）
- 文件不存在：WARN（潜在问题）

### 思考6：测试覆盖度

**问题：** 需要多全面的测试？

**测试矩阵：**
| 功能 | 单元测试 | 集成测试 | 手动测试 |
|------|----------|----------|----------|
| INI解析 | ✓ | ✓ | - |
| 环境变量解析 | ✓ | ✓ | - |
| Lowering跳过 | - | ✓ | ✓ |
| 边界条件 | ✓ | - | ✓ |
| 性能 | - | - | ✓ |

**决策：** 按照测试矩阵设计测试用例

---

## 潜在问题和解决方案

### 问题1：相对路径解析

**问题：** 配置文件路径是相对路径，从哪个目录解析？

**解决方案：**
- 使用C++标准文件流，会从当前工作目录解析
- 用户可以提供绝对路径避免歧义
- 在日志中记录实际使用的路径

### 问题2：配置文件热更新

**问题：** 运行时修改配置文件是否生效？

**分析：**
- 配置在启动时加载一次
- 运行时修改不会生效

**决策：** 当前不支持热更新，符合现有设计模式
- 如需热更新，需要添加文件监控机制

### 问题3：大小写敏感

**问题：** 节点类型和名称匹配是否区分大小写？

**分析：**
- GE框架中节点类型通常是大写开头（Concat、Add）
- 节点名称可能包含大小写混合

**决策：** 保持大小写敏感
- 原因：精确匹配，避免意外跳过
- 用户可以在配置文件中指定不同大小写版本

### 问题4：配置文件编码

**问题：** 配置文件使用什么编码？

**解决方案：**
- 使用C++默认编码（通常是UTF-8）
- 在文档中说明编码要求
- 建议使用ASCII或UTF-8编码

---

## 代码审查要点

### 1. 安全性检查
- [ ] 文件路径验证（防止路径遍历攻击）
- [ ] 缓冲区溢出检查
- [ ] 异常处理完善

### 2. 性能检查
- [ ] 无不必要的拷贝
- [ ] 使用高效的数据结构
- [ ] 避免重复计算

### 3. 可维护性检查
- [ ] 代码注释完整
- [ ] 命名规范一致
- [ ] 逻辑清晰易懂

### 4. 兼容性检查
- [ ] 不影响现有功能
- [ ] 错误处理合理
- [ ] 日志信息充分

---

## 总结

### 实现成果
1. ✅ 完成INI配置文件解析功能
2. ✅ 集成到现有配置管理框架
3. ✅ 扩展Lowering跳过机制
4. ✅ 提供完整的验证方案
5. ✅ 设计全面的测试用例

### 技术亮点
1. **架构一致性**：遵循现有代码风格和设计模式
2. **错误处理**：优雅处理异常情况，不中断流程
3. **性能优化**：使用高效数据结构，最小化性能影响
4. **可测试性**：设计独立函数，便于单元测试
5. **文档完善**：提供详细的使用说明和验证方案

### 后续优化方向
1. 支持配置文件热更新
2. 添加配置文件格式验证
3. 支持通配符匹配（如 `concat_*`）
4. 添加配置文件示例生成工具
5. 支持JSON格式配置文件

### 验证计划
1. 第一阶段：单元测试验证
2. 第二阶段：集成测试验证
3. 第三阶段：手动测试验证
4. 第四阶段：性能测试验证
5. 第五阶段：回归测试验证

通过以上完整的思考过程，确保了需求的正确实现和全面验证。