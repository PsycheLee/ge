# 历史原型库开发清单（并行开发）

## M0：接口对齐

### 数据结构定义（新增文件，提前上库）
**文件**：`compiler/graph/eager_style_graph_builder/es_generator/history_registry_types.h`

**核心数据结构**（纯内存，不做IO）：
```cpp
namespace ge {
namespace es {
namespace history {

// IR 原型的内存表示（与 JSON 协议对应，但独立于 JSON 格式）
struct IrInput {
  std::string name;
  IrInputType type;  // kIrInputRequired/Optional/Dynamic（复用现有枚举）
  int index;         // IR 中的位置
  std::vector<std::string> dtype;  // 可选，支持的数据类型列表
};

struct IrAttr {
  std::string name;
  std::string av_type;      // "Int"/"Float"/"Bool"/"String"/"Type"/"ListInt" 等
  bool required;
  std::string default_value;  // JSON 字符串编码
};

struct IrOpProto {
  std::string op_type;
  std::vector<IrInput> inputs_in_order;   // 按 index 排序
  std::vector<IrAttr> attrs_in_ir_order;   // 按 IR 定义顺序
  // outputs/subgraphs 如果对签名生成有影响也可带上（先最小化）
};

// 版本元信息
struct VersionMeta {
  std::string release_version;
  std::string release_date;  // YYYY-MM-DD
  std::string branch_name;    // 可选
};

// 签名参数（C++ 侧）
enum class ParamCxxKind {
  kEsTensorLikeRef,     // const EsTensorLike&
  kTensorHolderRef,     // const TensorHolder&
  kTensorHoldersVecRef, // const std::vector<EsTensorHolder>&
  kInt64, kFloat, kBool, kCString, /* ... 其他属性类型 ... */
  kNullptrT  // 仅用于防呆
};

struct Param {
  ParamCxxKind kind;
  std::string name;
  bool has_default;
  std::string default_expr;  // 如 "=nullptr" / "=0" / "=\"xx\""
};

struct Signature {
  std::vector<Param> params;
  bool is_deleted = false;
  bool is_deprecated = false;
  std::string deprecate_msg;
};

struct OverloadPlan {
  std::vector<Signature> signatures;  // 最终要生成的重载集合
  std::vector<std::string> warnings;  // 记录收敛/跳过原因
  // 可选：dump 约束信息（Runnable Dump 规则）
};

}  // namespace history
}  // namespace es
}  // namespace ge
```

### 公共提取器（避免 OpDesc/JSON/IrOpProto 转换逻辑重复）
**文件**：`compiler/graph/eager_style_graph_builder/es_generator/ir_proto_extractor.h/.cc`

```cpp
namespace ge {
namespace es {
namespace history {

// 公共提取器：统一 OpDesc ↔ IrOpProto 和 JSON ↔ IrOpProto 的转换逻辑
class IrProtoExtractor {
 public:
  // OpDesc → IrOpProto（A1 和 B2 都用）
  // 复用现有 utils.h 的 GetAllIrAttrsNamesAndTypeInOrder、op->GetIrInputs() 等
  static IrOpProto FromOpDesc(const OpDescPtr& op);
  
  // JSON → IrOpProto（A2 用，可选：如果 reader 直接解析也可以不用）
  static IrOpProto FromJson(const nlohmann::json& op_json);
};

}  // namespace history
}  // namespace es
}  // namespace ge
```

**职责说明**：
- **A1（OpDesc → JSON）**：`FromOpDesc` → 序列化为 JSON
- **A2（JSON → IrOpProto）**：JSON 解析 → `FromJson`（或直接解析后组装）
- **B2（OpDesc → IrOpProto）**：直接 `FromOpDesc`

### 接口边界（A 和 B 的对接点）
**文件**：`compiler/graph/eager_style_graph_builder/es_generator/history_registry_interface.h`

```cpp
namespace ge {
namespace es {
namespace history {

// A 侧输出：加载历史版本链（人员 A 实现）
// 返回：按 release_date 排序的版本链（旧->新），每个版本包含该 op_type 的 IrOpProto
struct HistoryContext {
  std::vector<VersionMeta> versions;
  std::vector<IrOpProto> proto_chain;  // 与 versions 一一对应
};

// 加载历史原型链（人员 A 实现）
// 输入：pkg_dir（如 "/path/to/registry/math"）、window_versions（一年窗口版本列表）、op_type
// 输出：HistoryContext（若历史不可用/部分损坏，返回空或跳过坏版本，记录 warnings）
HistoryContext LoadHistoryChain(const std::string& pkg_dir,
                                const std::vector<VersionMeta>& window_versions,
                                const std::string& op_type,
                                std::vector<std::string>& warnings);

// B 侧输入：规划重载（人员 B 实现）
// 输入：当前版本 IrOpProto、历史版本链
// 输出：OverloadPlan（默认策略：安全合并判定通过则 A0，否则 try0→A1→A2）
OverloadPlan PlanCppOverloads(const IrOpProto& current,
                              const HistoryContext& history,
                              std::vector<std::string>& warnings);

}  // namespace history
}  // namespace es
}  // namespace ge
```

---

## 人员 A：历史数据生成/读取/校验/降级

### A0：公共提取器（M0 对齐后，A 侧实现 `FromOpDesc`）

**新增文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/ir_proto_extractor.h/.cc`
  - `class IrProtoExtractor`
  - `static IrOpProto FromOpDesc(const OpDescPtr& op)`（A 侧实现，B 侧复用）
  - `static IrOpProto FromJson(const nlohmann::json& op_json)`（A 侧实现，A2 用）

**实现要点**：
- `FromOpDesc`：复用 `utils.h` 的 `GetAllIrAttrsNamesAndTypeInOrder(op)`、`op->GetIrInputs()` 等
- `FromJson`：从 JSON 解析结果组装 `IrOpProto`（字段映射与协议文档一致）
- **JSON 库**：使用仓内已有的 `nlohmann/json`（header-only）
  - Include：`#include <nlohmann/json.hpp>` 或 `#include "nlohmann/json.hpp"`
  - 命名空间：使用 `nlohmann::json`（编译定义 `nlohmann=ascend_nlohmann` 会自动处理命名空间别名）
  - CMake：在 `es_generator/CMakeLists.txt` 的 `gen_esb_impl` target 中 link `json` 库

**测试**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/ir_proto_extractor_unittest.cc`
  - 用例：给定 stub op，验证 `FromOpDesc` 提取的 `IrOpProto` 字段完整
  - 用例：给定 JSON，验证 `FromJson` 解析正确
  - 用例：`FromOpDesc` 与 `FromJson` 的 roundtrip 一致性（`FromOpDesc` → JSON → `FromJson` 结果一致）

---

### A1：结构化数据生成（`--extract-history`）

**新增文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/history_registry_writer.h/.cc`
  - `class HistoryRegistryWriter`
  - `void WriteRegistry(const std::string& output_dir, const std::string& release_version, const std::string& release_date, const std::string& branch_name, const std::vector<OpDescPtr>& all_ops)`
  - 内部：`void WriteIndexJson(...)`, `void WriteMetadataJson(...)`, `void WriteOperatorsJson(...)`

**实现要点**：
- `WriteOperatorsJson` 中：调用 `IrProtoExtractor::FromOpDesc(op)` 得到 `IrOpProto`，再序列化为 JSON
- 完成 `OpDesc → IrOpProto → JSON` 的转换链
- **JSON 序列化**：使用 `nlohmann::json` 进行序列化（`#include <nlohmann/json.hpp>`）

**修改文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/gen_esb.cc`
  - 在 `GenEsImpl` 中增加 `--extract-history` 分支
  - 调用 `HistoryRegistryWriter::WriteRegistry`

**测试**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/history_registry_writer_unittest.cc`
  - 用例：给定 stub op，验证生成的 JSON 字段齐全、必填正确、顺序稳定
  - 用例：验证目录结构符合协议（`index.json` + `registry/<ver>/metadata.json` + `registry/<ver>/operators.json`）

---

### A2：历史原型读取与窗口选择

**新增文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/history_registry_reader.h/.cc`
  - `class HistoryRegistryReader`
  - `std::vector<VersionMeta> LoadIndex(const std::string& pkg_dir)`  // 读取 index.json
  - `VersionMeta LoadMetadata(const std::string& pkg_dir, const std::string& version)`  // 读取 metadata.json
  - `IrOpProto LoadOpProto(const std::string& pkg_dir, const std::string& version, const std::string& op_type)`  // 从 operators.json 提取单个 op
  - `std::vector<VersionMeta> SelectWindowVersions(const std::vector<VersionMeta>& all_versions, const std::string& current_version, int window_days = 365)`  // 一年窗口筛选

**实现要点**：
- `LoadOpProto` 中：JSON 解析后，可调用 `IrProtoExtractor::FromJson` 或直接组装 `IrOpProto`（两种方式等价，选一种即可）
- **JSON 解析**：使用 `nlohmann::json` 进行解析（`#include <nlohmann/json.hpp>`）

**实现 `history_registry_interface.h` 中的 `LoadHistoryChain`**：
- 调用上述 reader 方法，组装 `HistoryContext`

**测试**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/history_registry_reader_unittest.cc`
  - 用例：读取最小 fixture JSON，验证解析正确
  - 用例：版本链排序（按 release_date）
  - 用例：窗口筛选（一年窗口边界）

**测试数据**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/fixtures/history_registry/`
  - `math/index.json`
  - `math/registry/v8.0.RC1/metadata.json`
  - `math/registry/v8.0.RC1/operators.json`（最小示例：1-2 个 op）

---

### A3：数据校验 + 错误处理/降级

**修改文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/history_registry_reader.cc`
  - 增加校验函数：`bool ValidateIndexJson(...)`, `bool ValidateOperatorsJson(...)`
  - 校验项：文件存在性、JSON 可解析、必填字段、`release_version`/目录一致性、`op_type` 唯一性、`index` 连续/不重复

**降级策略**（在 `LoadHistoryChain` 中实现）：
- 历史不可用/全损坏：返回空 `HistoryContext`，warnings 记录原因
- 部分版本损坏：跳过坏版本，保留可用版本，warnings 记录被跳过的版本

**测试**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/history_registry_reader_unittest.cc`（续）
  - 用例：文件缺失 → 返回空/降级
  - 用例：JSON 解析失败 → 返回空/降级
  - 用例：必填字段缺失 → 跳过该版本
  - 用例：部分版本损坏 → 保留可用版本

---

### A4：集成到 gen_esb 命令行

**修改文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/main.cc`
  - 新增 flags：`DEFINE_string(history_registry, "", "历史原型库分包目录")`
  - 新增 flags：`DEFINE_string(release_version, "", "当前版本号")`
  - 新增 flags：`DEFINE_bool(extract_history, false, "生成历史原型结构化数据")`

**修改文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/gen_esb.cc`
  - `GenEsImpl` 中根据 flags 调用 `HistoryRegistryWriter` 或传递 `history_registry` 给后续流程

---

## 人员 B：重载规划与 C++ 生成

### B1：中间模型（已在 M0 定义，B 侧负责维护）

**文件**：`compiler/graph/eager_style_graph_builder/es_generator/history_registry_types.h`
- 确保 `IrOpProto`、`Signature`、`OverloadPlan` 定义完整（B 侧可补充字段）

---

### B2：OverloadPlanner（核心）

**新增文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/overload_planner.h/.cc`
  - `class OverloadPlanner`
  - `OverloadPlan Plan(const IrOpProto& current, const HistoryContext& history)`

**内部模块**（可拆成私有方法）：
- `bool CanSafeMerge(const IrOpProto& current, const HistoryContext& history)`  // A0 判定
- `Signature BuildA0Signature(const IrOpProto& current, const std::vector<std::string>& new_inputs)`  // A0 单签名生成
- `std::vector<Signature> BuildTry0Signatures(const IrOpProto& v1, const IrOpProto& v2, const std::vector<std::string>& new_inputs)`  // try0：v1 + v2(xo2=nullptr)
- `std::vector<Signature> BuildA1Signatures(...)`  // A1：v1 + v2(xo2必选) + nullptr防呆
- `std::vector<Signature> BuildA2Signatures(...)`  // A2：v1 + v2(TensorHolder xo2必选) + nullptr防呆

**实现要点**：
- planner 入口接收 `IrOpProto`（当前版本），不直接依赖 `OpDesc`
- 在 `CppGenerator::GenOp` 中调用 `IrProtoExtractor::FromOpDesc(op)` 得到当前 `IrOpProto`，再传给 planner

**实现 `history_registry_interface.h` 中的 `PlanCppOverloads`**：
- 调用 `OverloadPlanner::Plan`

**测试**（重点，纯函数单测）：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/overload_planner_unittest.cc`
  - 用例：A0 命中（Foo 仅新增末尾可选输入、无属性位冲突）→ 返回单签名
  - 用例：try0 必然二义 → 收敛到 A1（保留 v1 + v2必选 + nullptr防呆）
  - 用例：A1 仍有字面量风险 → 收敛到 A2（TensorHolder）
  - 用例：仅新增可选属性 → 不新增重载，追加到最新接口末尾
  - 用例：无历史版本 → 返回当前版本单签名（A0）

---

### B3：Gate1/Gate2 与防呆生成

**新增文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/ambiguity_checker.h/.cc`
  - `class AmbiguityChecker`
  - `std::pair<int, int> CallRange(const Signature& s)`  // Gate1：计算 [req, total]
  - `bool HasCallRangeOverlap(const Signature& a, const Signature& b)`  // Gate1：区间交集
  - `bool HasPotentialAmbiguityByTypicalArgs(const Signature& a, const Signature& b)`  // Gate2：典型实参集合检查
  - `std::set<std::string> TypicalTokens(ParamCxxKind kind)`  // 典型实参 token 集合

**防呆生成**（在 `OverloadPlanner` 中）：
- `Signature BuildNullptrGuardSignature(const Signature& v2, int new_input_index)`  // 生成 nullptr delete 重载

**测试**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/ambiguity_checker_unittest.cc`
  - 用例：Gate1 无交集 → 直接判安全
  - 用例：Gate1 有交集 → 进入 Gate2
  - 用例：Gate2 典型实参冲突 → 判二义性
  - 用例：Gate2 典型实参不冲突 → 判安全

---

### B4：CppGenerator 对接

**修改文件**：
- `compiler/graph/eager_style_graph_builder/es_generator/cpp_generator.h/.cc`
  - `CppGenerator::GenOp` 改为：
    1. 调用 `IrProtoExtractor::FromOpDesc(op)` 得到当前 `IrOpProto`
    2. 调用 `LoadHistoryChain` 得到历史版本链（若无历史数据则返回空）
    3. 调用 `PlanCppOverloads` 得到 `OverloadPlan`
    4. 对 `plan.signatures` 循环生成
  - 新增：`void GenSignature(const OpDescPtr& op, const Signature& sig, std::stringstream& h_stream)`  // 生成单个签名
  - 新增：`void GenGuardSignature(const Signature& guard, std::stringstream& h_stream)`  // 生成防呆签名（deprecated+delete）

**保持兼容**：
- 无历史数据时，`PlanCppOverloads` 返回单签名（A0），行为与现有一致

**测试**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/cpp_generator_unittest.cc`（扩展现有）
  - 用例：给定 `OverloadPlan`（手工构造），验证生成的 `.h` 包含预期重载签名
  - 用例：验证防呆签名包含 `[[deprecated]]` 和 `= delete`

---

### B5：集成测试（端到端）

**新增文件**：
- `tests/ut/ge/graph/eager_style_graph_builder/es_generator/history_registry_integration_unittest.cc`
  - 用例：最小 fixture history + stub op → 生成头文件，断言关键签名存在（golden 片段比对）
  - 用例：编译级验证（可选）：生成临时 TU，验证 `Foo(x,xo1,nullptr)` 会报错/提示

---

## M2：集成与联调（1-2天，两人一起）

### 集成点
1. **A 侧完成 `LoadHistoryChain`** → B 侧用真实 reader 替换手工构造的 `HistoryContext`
2. **B 侧完成 `PlanCppOverloads`** → A 侧在 `GenEsImpl` 中调用 planner
3. **端到端测试**： 
- 真实 `gen_esb --history-registry=...` 跑通，生成的头文件符合预期
### 联调检查清单
- [ ] 无历史数据时，行为与现有一致（单签名）
- [ ] 有历史数据且可安全合并时，生成 A0 单签名
- [ ] 有历史数据且需保留 v1 时，生成 v1 + v2 + 防呆
- [ ] 历史数据损坏时，降级到单签名（不崩溃）
- [ ] `--extract-history` 生成的 JSON 可被 reader 正确解析

---

## 文件清单汇总

### 新增文件（公共模块，M0 对齐）
- `compiler/.../es_generator/history_registry_types.h`（数据结构定义）
- `compiler/.../es_generator/history_registry_interface.h`（A/B 对接接口）
- `compiler/.../es_generator/ir_proto_extractor.h/.cc`（公共提取器，A 侧实现，B 侧复用）
- `tests/ut/.../es_generator/ir_proto_extractor_unittest.cc`

### 新增文件（A 侧）
- `compiler/.../es_generator/history_registry_writer.h/.cc`
- `compiler/.../es_generator/history_registry_reader.h/.cc`
- `tests/ut/.../es_generator/history_registry_writer_unittest.cc`
- `tests/ut/.../es_generator/history_registry_reader_unittest.cc`
- `tests/ut/.../es_generator/fixtures/history_registry/math/...`（测试数据）

### 新增文件（B 侧）
- `compiler/.../es_generator/overload_planner.h/.cc`
- `compiler/.../es_generator/ambiguity_checker.h/.cc`
- `tests/ut/.../es_generator/overload_planner_unittest.cc`
- `tests/ut/.../es_generator/ambiguity_checker_unittest.cc`
- `tests/ut/.../es_generator/history_registry_integration_unittest.cc`

### 修改文件（A 侧）
- `compiler/.../es_generator/gen_esb.cc`
- `compiler/.../es_generator/main.cc`
- `compiler/.../es_generator/CMakeLists.txt`（新增：在 `gen_esb_impl` 的 `target_link_libraries` 中添加 `json`）

### 修改文件（B 侧）
- `compiler/.../es_generator/cpp_generator.h/.cc`
- `tests/ut/.../es_generator/cpp_generator_unittest.cc`（扩展）

---

## 开发顺序建议

### 第1周（并行）
- **M0（0.5天）**：两人一起对齐数据结构与接口
- **A**：A0（`IrProtoExtractor::FromOpDesc` 实现）+ A1（extract-history 写出）+ A2（reader 基础读取）+ UT
- **B**：B1（类型定义确认）+ B2（planner 核心逻辑，手工构造输入）+ B3（Gate1/2）+ UT
- **C**：C1（generate_es_package.cmake 生成静态库）

### 第2周（并行）
- **A**：A3（校验/降级）+ A4（命令行集成）+ UT
- **B**：B4（CppGenerator 对接）+ B5（集成测试）+ UT
- **C**：C2（generate_es_package.cmake 可以调用 gen_esb， 传递对应的参数）

### 第3周（集成）
- **M3**：3人联调（C主导） + 端到端测试 + 修复边界 case

---

## 关键风险与规避

1. **测试稳定性**：golden 比对只断言“签名存在性”，避免文件头/排序导致脆弱测试
2. **错误处理一致性**：A 侧降级策略要能被 UT 覆盖，B 侧 planner 对空历史要有明确行为 
3. **组件依赖**： 
- generate_es_package.cmake 中依赖工程组配置对应的宏和历史原型路径信息，保证调用gen_esb时传递正确的参数
- 算子工程实现对静态库和历史原型信息的打包，完成完整的兼容性功能