# OM2外置权重加载执行开发计划

## 1. 目标

本文档基于 [OM2外置权重加载执行设计.md](./OM2外置权重加载执行设计.md) 拆分实现步骤，目标是按小步推进 OM2 外置权重能力落地，并在每一步同步补齐足够的 UT/ST 看护。  
每一步都要求满足以下原则：

- 代码功能可独立验收；
- 新增行为有明确的 UT 看护；
- 关键用户路径有对应 ST 覆盖；
- 本步骤完成后主干仍保持可编译、可测试、可继续增量演进。

## 2. 分步计划

### 2.1 测试策略说明

本计划中的 UT/ST 看护按三层组织，避免把 `FileConst` 的核心逻辑错误地压在 executor 的 `dlopen` 桩路径上测试：

- `FileConst` 模块 UT
  - 直接测试 `FileConst` 独立模块的接口；
  - 不依赖完整 executor，不依赖最终 `dlopen`；
  - 重点覆盖路径恢复、`file_name` 查找、`offset/size` 校验、`INDIVIDUAL / COMBINED` 内部维护与外部传入逻辑。
- executor UT
  - 继续基于 [om2_model_executor_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/executor/om2_model_executor_unittest.cc) 中现有 fake so / `dlopen` 测试模式；
  - 重点验证 executor 对 `model_meta.json` / `constants.json` 的消费、`work_ptr` 与 `constants[]` 的组装，以及最终对 `Om2ModelCreate` 的调用边界；
  - 不把文件加载、combined cache 等核心 `FileConst` 行为只放在这一层验证。
- ST
  - 走真实打包产物 + executor 加载链路；
  - 允许底层模型 so 仍使用 fake model 实现；
  - 重点验证 ACL 入参、打包产物、路径恢复、权重加载与最终加载成功的整链路行为。

按这个策略，`FileConst` 相关能力的主看护应以独立模块 UT 为主，executor UT 只负责最后一公里的组装和集成边界。

### Step 1：打包元信息基础落地

**目标**

- 在 OM2 打包侧引入 const 元信息结构；
- `SaveConstants` 不再只写 `weight_size`，同时写出 const 粒度配置；
- `model_meta.json` 增加 `work_size`；
- 保持当前 executor 兼容，先以“元信息落盘正确”为验收目标。

**实现重点**

- 定义 OM2 const 元信息结构，至少包含 `index / external / file_name / offset / size`；
- `constants.json` 中每个 const 条目优先以 `op_name` 作为 key，value 内写入 `file_name / index / external / offset / size`；若暂时无法稳定定位源 const 节点，则允许退化为 `constant_<index>`；
- 更新 `SaveConstants` 的 json 输出；
- 更新 `SaveModelInfo` 或相关元信息输出，补充 `work_size`。

**UT 看护**

- 扩展 [om2_package_helper_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/graph/load/om2_package_helper_unittest.cc)
- 新增断言：
  - `model_meta.json` 中包含 `work_size`
  - `constants.json` 中包含 const 粒度字段
  - `INTERNAL` 场景下 const 条目 key/value 结构正确，且 value 中包含 `file_name`
  - `INTERNAL` 场景下 `index / offset / size` 正确

**ST 看护**

- 扩展 [test_om2.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_om2.cc)
- 验证 OM2 打包产物中 `model_meta.json` 和 `constants.json` 存在且结构正确

### Step 2：codegen 侧固化 const index 与元信息回传

**目标**

- `ProgramGenerator` 显式收集 const 元信息；
- 将当前 codegen const index 固化到元信息中；
- `Om2CodegenAndCompile` 和 `SaveCodegenArtifacts` 能回传这份元信息。

**实现重点**

- 在 `ProgramGenerator` 中建立唯一 const 注册表；
- 用当前 `const_0 / const_1 / ...` 语义作为 `index` 唯一来源；
- 对 `FILECONSTANT` 补充静态收集逻辑；
- 新增 `FILECONSTANT` 全局变量名映射，作用与当前内嵌 const 的 `weight_offset_to_varname` 类似，但 key 取 `FILECONSTANT` 的编译态 output offset；
- 参照老 `DavinciModel::MapNodeAddressesToCombinedWeight` 的语义，当前按单输出 `FILECONSTANT` 处理，直接使用唯一 output offset 建映射；
- `ProcessLoadTask` 在处理 `FILECONSTANT` 任务时按唯一 output offset 预登记变量名；
- 调整 `om2_model_utils` 接线顺序：先根据源 `FILECONSTANT` 节点的 output offset 查询变量名，再处理当前内嵌 const 分支；
- `Om2CodegenAndCompile` 返回 `output_files + const_metas`；
- `SaveCodegenArtifacts` 接收并向上回传 const 元信息。

**UT 看护**

- 扩展 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
- 重点覆盖：
  - 内嵌 const 的 `index` 固化
  - `FILECONSTANT` 可被补充收集
  - 多个 const 编号稳定
  - 同一 `FILECONSTANT` 多次使用时变量名稳定且不重复声明
  - `om2_model_utils` 能按源 `FILECONSTANT` 的 output offset 优先命中变量名映射
- 视需要扩展 [om2_codegen_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_codegen_unittest.cc)
- 验证 codegen 结果可带出 const 元信息

**ST 看护**

- 扩展 [test_om2.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_om2.cc)
- 验证实际打包后的 `constants.json` 与 codegen const index 对齐

### Step 3：codegen 接口改造为 `constants + work_ptr`

**目标**

- `GenConstInputs` 从 `GET_ADDR(total_weight_mem_ptr_, offset)` 切换为 `constants[index]`；
- `Om2ModelCreate/CreateFunc` 切换为 `constants + work_ptr` 语义；
- 生成代码不再依赖模型内部申请 const/work memory。

**实现重点**

- 更新 `ProgramGenerator::GenConstInputs`
- 更新 `GenerateInterfaceHeader / GenerateResourcesSource / GenerateLoadAndRunSource`
- 修改 `Om2ModelCreate` 和 `CreateFunc` 原型
- 调整生成的 `Om2Model` 资源持有语义
- 保留 `total_dev_mem_ptr_` 命名，但将其语义改为外部传入的 `work_ptr` 基址
- const 访问统一切到 `constants[]`，不再依赖单一权重基址
- `InitResources / ReleaseResources` 不再申请或释放外部传入的 work / const memory

**UT 看护**

- 扩展 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
- 新增断言：
  - 生成代码中使用 `constants[index]`
  - 接口原型包含 `void **constants, void *work_ptr`
  - 生成的 `Om2Model` 资源初始化代码不再申请 / 释放外部传入 work / const memory
- 扩展 [om2_model_executor_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/executor/om2_model_executor_unittest.cc) 中的 fake interface/header
- 确保测试工程仍可被 executor 正常加载
- 该层仍以 fake so 为基础，只验证新接口参数是否被正确传入，不承担 `FileConst` 文件加载逻辑主看护

**ST 看护**

- 扩展 [test_om2.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_om2.cc)
- 验证新接口生成的 OM2 模型仍可正常跑通基本加载与执行

### Step 4：ACL 与 OM2 executor 入参贯通

**目标**

- ACL 到 `LoadOm2ExecutorFromData` 的 `Om2ModelLoadArg` 贯通；
- `loadWithConfig`、`LoadFromFileWithMem`、`LoadFromMemWithMem` 能将 OM2 路径所需参数正确下传；
- `QuerySize / QuerySizeFromMem` 能在 OM2 路径下返回正确结果。
- OM2 的 ACL 资源配置行为与 OM 保持一致；
- 同类错误场景的错误码与 OM 保持一致。

**实现重点**

- 更新 ACL 侧 OM2 分支
- 更新 `LoadOm2ExecutorFromData` 新签名
- OM2 执行器补充 `GetOm2MemAndWeightSize()` 消费 `model_meta.json` / `constants.json`
- 增加 ACL 行为一致性约束：
  - 若 OM 路径下未设置用户外置权重内存，则 OM2 路径也不得引入不同的默认用户内存语义；
  - OM 与 OM2 在相同类型的参数错误、配置错误和资源错误场景下返回一致的错误码。

**UT 看护**

- 扩展 [acl_model_unittest.cpp](/home/xiezhengkai/gitcode/ge/tests/acl_ut/ut/acl/testcase/acl_model_unittest.cpp)
- 重点覆盖：
  - `loadWithConfig` OM2 分支路由
  - `LoadFromFileWithMem / LoadFromMemWithMem` OM2 分支组装 `Om2ModelLoadArg`
  - `QuerySize / QuerySizeFromMem` OM2 返回值
  - 未设置用户外置权重内存时，OM2 行为与 OM 保持一致
  - 同类错误场景下返回与 OM 一致的错误码
- 扩展 [om2_model_executor_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/executor/om2_model_executor_unittest.cc)
- 验证 `LoadOm2ExecutorFromData` 新签名路径

**ST 看护**

- 扩展 [test_om2.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_om2.cc)
- 覆盖：
  - 从文件加载
  - 从内存加载
  - `loadWithConfig` 路径
  - `QuerySize` 路径

### Step 5：executor 内部 `work_ptr` 与 `INTERNAL` const 处理

**目标**

- executor 支持 IO/FM 内存“外部传入 / 内部维护”两种场景；
- executor 支持内置权重“外部传入 / 内部维护”两种场景；
- 能正确组装所有 `external == INTERNAL` 的 `constants[index]`。

**实现重点**

- 实现 `PrepareWorkMemory`
- 实现 `PrepareConstants` 中 `INTERNAL` 分支
- 内部维护场景下，parse 后 host 权重专门执行 H2D
- 外部传入场景下，将 `weight_ptr/weight_size` 视为外部提供的 device 权重内存，完成大小校验后，将 parse 得到的 host 权重拷贝到该 device 基址，再按该基址回填
- fake create 和模型侧需能验证 `work_ptr -> total_dev_mem_ptr_` 的承接关系
- executor 只负责传入 `constants[]`，模型侧不再拥有 work / const memory 生命周期
- 内部维护场景统一通过 rt 接口申请内存，不再依赖 `MemManager`

**UT 看护**

- 扩展 [om2_model_executor_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/executor/om2_model_executor_unittest.cc)
- 重点覆盖：
  - `work_ptr` 外部传入校验成功/失败
  - `work_ptr` 内部申请路径
  - `INTERNAL` const 使用外部 `weight_ptr` 时，将 archive 中的 host 权重拷贝到该外部 device 基址
  - `INTERNAL` const 使用内部 H2D 后地址回填
  - fake `Om2ModelCreate` 接收到的 `work_ptr` 和 `constants[]` 是否符合预期
  - 外部传入的 work / const memory 不会被 `ReleaseResources` 释放

**ST 看护**

- 扩展 [test_om2.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_om2.cc)
- 覆盖：
  - work memory 外部传入
  - work memory 内部维护
  - 内置权重外部传入
  - 内置权重内部维护

### Step 6：`FileConst` 模块基础能力与 `INDIVIDUAL` 场景

**目标**

- 新增独立 `FileConst` 模块；
- 支持外置权重目录恢复、`file_name` 查找、用户内存 map 构建；
- 先打通 `INDIVIDUAL` 场景的外部传入和内部维护。

**实现重点**

- 实现 `BuildUserFileConstMemMap`
- 实现 `ResolveFileConstWeightDir / ResolveFileConstFilePath`
- 实现 `PrepareExternalConst` 和 `HandleIndividualConst`
- 将 `ReadFileSliceToHost / CopyFileSliceToDevice` 以 OM2 侧 helper 方式接入
- `PrepareConstants` 先按 `external` 将 const 分类为 `INTERNAL / COMBINED / INDIVIDUAL`
- executor 侧拆分 `PrepareInternalConsts / PrepareCombinedConsts / PrepareIndividualConsts`
- `ThreadPool` 落在 `PrepareIndividualConsts` 的内部维护子路径，对齐老 `DavinciModel::InitNodes -> InitFileConstant`

**UT 看护**

- 新增 `FileConst` 模块对应 UT
- 若独立模块落在 `runtime/om2`，优先在 `tests/ge/ut/ge/executor` 下新增 `file_const_loader_unittest.cc` 或同类文件；
- [file_constant_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/file_constant_unittest.cc) 仅作为路径恢复、文件切片读取等通用能力的补充参考，不作为 OM2 executor 主看护
- 重点覆盖：
  - `weight_path` 优先
  - `om_path -> weight_dir` 推导
  - `file_name` 到真实路径恢复
  - `INDIVIDUAL` 用户内存映射
  - `INDIVIDUAL` 文件读取与 H2D
  - `INDIVIDUAL` 内部维护路径
  - `INDIVIDUAL` 基于 `ThreadPool` 的内部维护路径

**ST 看护**

- 扩展 [test_file_constant.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_file_constant.cc)
- 覆盖：
  - `INDIVIDUAL` 外置权重外部传入
  - `INDIVIDUAL` 外置权重内部维护

### Step 7：`COMBINED` 场景与复用逻辑

**目标**

- 打通 `COMBINED` 场景；
- 支持用户传入 combined 文件对应的 device memory；
- 支持内部维护时整文件加载一次并按 `offset` 复用；
- `COMBINED` 主路径保持串行整文件加载一次并复用，不引入额外并发分发。

**实现重点**

- 实现 `HandleCombinedConst`
- `PrepareConstants` 分类后由 `PrepareCombinedConsts` 统一处理 `COMBINED`
- 增加 `file_name -> combined base addr` 缓存
- 按 `offset + size` 做边界校验
- 通过 `file_name -> combined base addr` 缓存复用整文件加载结果

**UT 看护**

- 扩展 `FileConst` 模块 UT，并补充 [om2_model_executor_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/executor/om2_model_executor_unittest.cc) 的集成边界校验
- 重点覆盖：
  - `COMBINED` 用户内存路径
  - `COMBINED` 内部维护路径
  - 同文件多个 const 的地址复用
  - `offset/size` 越界校验
  - `COMBINED` 串行加载 + 地址复用路径

**ST 看护**

- 扩展 [test_file_constant.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_file_constant.cc)
- 覆盖：
  - `COMBINED` 外部传入
  - `COMBINED` 内部维护
  - 多 const 共享同一 combined 文件

### Step 8：联调收口与回归补齐

**目标**

- 联通 ACL、打包/codegen、executor 三段链路；
- 覆盖内置权重、外置权重、IO/FM 内存混合场景；
- 补齐回归 UT/ST，确保功能完成后覆盖足够。

**实现重点**

- 完成 `loadWithConfig` 到 `Om2ModelCreate` 的全链路联调
- 验证 `INTERNAL / COMBINED / INDIVIDUAL` 混合存在场景
- 验证混合资源场景：同一模型同时使用外部 `work_ptr`、外部内置权重 device 内存，以及用户传入的 `INDIVIDUAL / COMBINED` 外置权重内存
- 收敛错误码、日志和边界校验
- 回归确认 ACL 行为一致性：
  - OM 不允许的资源配置行为，OM2 也不放开；
  - 同类错误场景下 OM 与 OM2 使用一致错误码；
- 明确内部维护场景统一通过 rt 接口申请内存，不引入 `MemManager`

**UT 看护**

- 回归执行：
  - [om2_package_helper_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/graph/load/om2_package_helper_unittest.cc)
  - [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
  - [om2_codegen_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_codegen_unittest.cc)
  - [om2_model_executor_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/executor/om2_model_executor_unittest.cc)
  - `FileConst` 模块新增 UT
  - [file_constant_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/file_constant_unittest.cc)
  - [acl_model_unittest.cpp](/home/xiezhengkai/gitcode/ge/tests/acl_ut/ut/acl/testcase/acl_model_unittest.cpp)

**ST 看护**

- 回归执行：
  - [test_om2.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_om2.cc)
  - [test_file_constant.cc](/home/xiezhengkai/gitcode/ge/tests/ge/st/testcase/test_file_constant.cc)

## 3. 验收要求

按本计划完成后，验收要求如下：

- `constants.json` 和 `model_meta.json` 能完整表达 executor 所需静态信息；
- `op_name` 若存在，则来源明确，直接对应源 const 节点名，并作为 const 条目的辅助字段保存；
- codegen 统一按 `constants[index]` 消费 const；
- `FILECONSTANT` 变量名映射稳定生效，`om2_model_utils` 接线顺序与设计一致；
- `Om2ModelCreate` 与 executor 新接口语义一致；
- `total_dev_mem_ptr_` 若保留命名，其语义已明确为外部传入 `work_ptr` 基址；
- ACL 到 OM2 executor 的参数链路打通；
- ACL 行为与 OM 保持一致，未设置用户外置权重内存等约束场景不出现语义分叉；
- 同类错误场景下 OM 与 OM2 返回一致错误码；
- `INTERNAL / COMBINED / INDIVIDUAL` 三种模式均可正常加载；
- IO/FM 内存、内置权重、外置权重均支持外部传入和内部维护；
- 对应 UT/ST 全部补齐并通过。

## 4. 说明

- 若后续补充并发优化，`ThreadPool` 优先用于 `INDIVIDUAL` 内部维护路径，不进入 `COMBINED` 主路径；
- 内部维护场景统一通过 rt 接口申请内存，不引入 `MemManager`；
- 若实现过程中发现某一步需要额外拆分，应保持“每步功能可独立验收、每步有 UT/ST 看护”的原则继续细化。
