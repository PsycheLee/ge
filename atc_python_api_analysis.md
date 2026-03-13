# GE ATC Python API封装分析报告

## 概述

本报告分析了GE（Graph Engine）的ATC（Ascend Tensor Compiler）功能，提出了将其封装为Python API的方案，包括需要封装的C++ API清单、架构设计和实现建议。

---

## 一、ATC功能分析

### 1.1 ATC的核心功能

ATC是GE的离线模型编译工具，主要功能包括：

1. **多框架模型解析**：支持Caffe、TensorFlow、ONNX、MindSpore模型
2. **图编译优化**：算子融合、内存优化、流规划等
3. **离线模型生成**：生成.om文件用于推理部署
4. **模型格式转换**：模型↔JSON互转
5. **动态shape支持**：动态batch、动态图像尺寸、动态维度
6. **单算子编译**：支持单个算子的编译
7. **模型信息查询**：显示模型详细信息

### 1.2 ATC的核心流程

```
输入模型（框架模型）→ 解析器 → AscendIR图 → 优化编译 → 离线模型（.om）
```

---

## 二、ATC使用的C++ API清单

### 2.1 OMG（Offline Model Generator）模块API

**位置**：`inc/framework/omg/omg.h`

| API名称 | 功能描述 | Python封装优先级 |
|---------|---------|-----------------|
| `InitDomiOmgContext` | 初始化OMG上下文，设置输入shape、格式、动态输入等 | 高 |
| `ParseGraph` | 解析模型文件为Graph对象，支持多框架 | 高 |
| `ConvertOm` | OM模型与JSON文件互转 | 中 |
| `ConvertPbtxtToJson` | pbtxt格式转JSON | 中 |
| `ConvertFwkModelToJson` | 框架模型转JSON | 中 |
| `SetOutputNodeInfo` | 设置输出节点信息 | 高 |
| `DumpInfershapeJson` | 导出infershape JSON | 中 |
| `CheckParamForAirInput` | 检查AIR输入参数 | 中 |

### 2.2 GeGenerator模块API

**位置**：`inc/framework/generator/ge_generator.h`

| API名称 | 功能描述 | Python封装优先级 |
|---------|---------|-----------------|
| `GeGenerator::GetInstance` | 获取GeGenerator单例 | 高 |
| `Initialize` | 初始化生成器，设置编译选项 | 高 |
| `Finalize` | 清理资源 | 高 |
| `GenerateOfflineModel` | 生成离线模型文件（.om） | 高 |
| `GenerateOnlineModel` | 生成在线模型内存缓冲 | 中 |
| `BuildSingleOpModel` | 单算子模型编译 | 中 |
| `BuildSingleOpGraph` | 构建单算子图 | 中 |

### 2.3 GELib模块API

**位置**：`api/gelib/gelib.h`

| API名称 | 功能描述 | Python封装优先级 |
|---------|---------|-----------------|
| `GELib::Initialize` | 初始化GE库，设置全局选项 | 高 |
| `GELib::GetInstance` | 获取GELib实例 | 高 |
| `GELib::Finalize` | 清理GE库资源 | 高 |
| `GELib::InitFlag` | 检查初始化状态 | 中 |

### 2.4 ACL Graph Build API

**位置**：`inc/external/ge/ge_ir_build.h`

| API名称 | 功能描述 | Python封装优先级 |
|---------|---------|-----------------|
| `aclgrphBuildInitialize` | 初始化构建环境 | 高 |
| `aclgrphBuildFinalize` | 清理构建环境 | 高 |
| `aclgrphBuildModel` | 构建模型到内存缓冲 | 高 |
| `aclgrphSaveModel` | 保存模型到文件 | 高 |
| `aclgrphGenerateForOp` | 生成单算子图 | 中 |
| `aclgrphSetOpAttr` | 设置算子属性 | 中 |
| `aclgrphGetIRVersion` | 获取IR版本 | 低 |

### 2.5 Graph数据结构API

**位置**：`graph/graph.h`

| 类/API名称 | 功能描述 | Python封装优先级 |
|-----------|---------|-----------------|
| `Graph` | 图对象，核心数据结构 | 高 |
| `Graph::GetName` | 获取图名称 | 高 |
| `Graph::SetName` | 设置图名称 | 高 |
| `Graph::AddDataEdge` | 添加数据边 | 高 |
| `Graph::AddControlEdge` | 添加控制边 | 高 |
| `Graph::GetAllNodes` | 获取所有节点 | 中 |
| `Graph::SaveToAir` | 保存为AIR格式 | 高 |

### 2.6 核心数据结构

**OmgContext**（`inc/framework/omg/omg_inner_types.h`）

| 字段名 | 类型 | 描述 |
|--------|------|------|
| `format` | domiTensorFormat_t | 输入格式 |
| `input_nodes_format_map` | unordered_map | 输入节点格式映射 |
| `input_dims` | map | 输入维度 |
| `out_nodes_map` | map | 输出节点映射 |
| `dynamic_batch_size` | string | 动态batch大小 |
| `dynamic_image_size` | string | 动态图像尺寸 |
| `dynamic_dims` | string | 动态维度 |
| `type` | FrameworkType | 框架类型 |
| `run_mode` | RunMode | 运行模式 |

**RunMode枚举**（`inc/framework/omg/omg_inner_types.h`）

| 值 | 名称 | 描述 |
|----|------|------|
| 0 | GEN_OM_MODEL | 生成离线模型 |
| 1 | MODEL_TO_JSON | 转换为JSON |
| 3 | ONLY_PRE_CHECK | 仅预检查 |
| 5 | PBTXT_TO_JSON | pbtxt转JSON |
| 6 | DISPLAY_OM_INFO | 显示模型信息 |
| 7 | GEN_OM2_MODEL | 转换为OM2格式 |

---

## 三、ATC命令行参数映射

### 3.1 必需参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--model` | - | string | 模型文件路径 |
| `--output` | - | string | 输出文件路径 |
| `--framework` | FRAMEWORK_TYPE | int | 框架类型（0:Caffe, 1:MindSpore, 3:TF, 5:ONNX） |

### 3.2 输入相关参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--input_format` | - | string | 输入格式（NCHW/NHWC/ND等） |
| `--input_shape` | - | string | 输入shape |
| `--input_shape_range` | - | string | 输入shape范围（已废弃） |
| `--input_hint_shape` | INPUT_HINT_SHAPE | string | 输入shape提示 |
| `--dynamic_batch_size` | - | string | 动态batch大小 |
| `--dynamic_image_size` | - | string | 动态图像尺寸 |
| `--dynamic_dims` | - | string | 动态维度 |
| `--input_fp16_nodes` | INPUT_FP16_NODES | string | FP16输入节点 |

### 3.3 输出相关参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--out_nodes` | OUTPUT_NODE_NAME | string | 输出节点 |
| `--output_type` | OUTPUT_DATATYPE | string | 输出数据类型 |

### 3.4 精度相关参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--precision_mode` | PRECISION_MODE | string | 精度模式 |
| `--precision_mode_v2` | PRECISION_MODE_V2 | string | 精度模式V2 |
| `--op_precision_mode` | OP_PRECISION_MODE | string | 算子精度模式 |
| `--allow_hf32` | ALLOW_HF32 | string | 允许HF32 |
| `--op_select_implmode` | OP_SELECT_IMPL_MODE | string | 算子实现模式 |
| `--optypelist_for_implmode` | OPTYPELIST_FOR_IMPLMODE | string | 实现模式算子列表 |
| `--modify_mixlist` | MODIFY_MIXLIST | string | 混合精度配置文件 |

### 3.5 优化相关参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--buffer_optimize` | BUFFER_OPTIMIZE | string | Buffer优化 |
| `--fusion_switch_file` | FUSION_SWITCH_FILE | string | 融合开关文件 |
| `--enable_small_channel` | ENABLE_SMALL_CHANNEL | string | 小通道优化 |
| `--enable_compress_weight` | ENABLE_COMPRESS_WEIGHT | string | 权重压缩 |
| `--compression_optimize_conf` | COMPRESSION_OPTIMIZE_CONF | string | 压缩优化配置 |
| `--sparsity` | ENABLE_SPARSE_MATRIX_WEIGHT | int | 稀疏矩阵 |
| `--enable_single_stream` | ENABLE_SINGLE_STREAM | string | 单流模式 |
| `--ac_parallel_enable` | AC_PARALLEL_ENABLE | string | AC并行 |
| `--tiling_schedule_optimize` | TILING_SCHEDULE_OPTIMIZE | string | Tiling调度优化 |

### 3.6 设备相关参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--soc_version` | SOC_VERSION | string | SoC版本 |
| `--virtual_type` | VIRTUAL_TYPE | int | 虚拟化类型 |
| `--core_type` | CORE_TYPE | string | 核心类型 |
| `--aicore_num` | AICORE_NUM | string | AI Core数量 |
| `--device_id` | TUNE_DEVICE_IDS | string | 设备ID |

### 3.7 调试相关参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--op_debug_level` | OP_DEBUG_LEVEL | int | 调试级别 |
| `--debug_dir` | DEBUG_DIR | string | 调试文件目录 |
| `--op_debug_config` | OP_DEBUG_CONFIG | string | 调试配置 |
| `--log` | - | string | 日志级别 |
| `--save_original_model` | SAVE_ORIGINAL_MODEL | string | 保存原始模型 |

### 3.8 其他参数

| 命令行参数 | C++选项键 | 类型 | 描述 |
|-----------|-----------|------|------|
| `--mode` | - | int | 运行模式 |
| `--weight` | - | string | 权重文件（Caffe） |
| `--insert_op_conf` | INSERT_OP_FILE | string | 算子插入配置 |
| `--singleop` | - | string | 单算子配置 |
| `--op_compiler_cache_dir` | OP_COMPILER_CACHE_DIR | string | 编译缓存目录 |
| `--op_compiler_cache_mode` | OP_COMPILER_CACHE_MODE | string | 编译缓存模式 |
| `--disable_reuse_memory` | OPTION_EXEC_DISABLE_REUSED_MEMORY | int | 禁用内存复用 |
| `--deterministic` | DETERMINISTIC | string | 确定性计算 |
| `--host_env_os` | OPTION_HOST_ENV_OS | string | 目标OS类型 |
| `--host_env_cpu` | OPTION_HOST_ENV_CPU | string | 目标CPU类型 |

---

## 四、现有Python API分析

### 4.1 当前Python绑定架构

GE当前使用**双层架构**进行Python封装：

1. **C API包装层**（`ge_api_c_wrapper/*.cc`）
   - 使用extern "C"提供C兼容接口
   - 提供稳定的ABI接口

2. **Python ctypes层**（`ge/_capi/*.py`）
   - 使用ctypes调用C API
   - 无需重新编译

3. **高级Python接口层**（`ge/*.py`）
   - 面向对象的Python接口
   - 自动资源管理

### 4.2 已封装的功能

- ✅ Graph构建和操作
- ✅ Node操作
- ✅ Tensor操作
- ✅ Session运行时
- ✅ Eager Style图构建
- ❌ **ATC编译功能（缺失）**

### 4.3 技术选择建议

对于ATC Python API封装，建议使用**pybind11**：

**优点**：
- 类型安全，自动类型转换
- 现代C++支持（C++11/14/17）
- 更好的Python集成
- 自动处理引用计数和内存管理

**缺点**：
- 需要重新编译
- C++编译依赖

---

## 五、Python API设计方案

### 5.1 核心类设计

```python
# ATC编译器主类
class ATCCompiler:
    """ATC离线模型编译器"""

    def __init__(self):
        """初始化编译器"""

    def initialize(self, options: Dict[str, str]) -> bool:
        """初始化编译环境

        Args:
            options: 编译选项字典

        Returns:
            是否初始化成功
        """

    def compile_model(self,
                     model_file: str,
                     output_file: str,
                     framework: FrameworkType,
                     **kwargs) -> CompileResult:
        """编译模型

        Args:
            model_file: 模型文件路径
            output_file: 输出文件路径
            framework: 框架类型
            **kwargs: 其他编译选项

        Returns:
            编译结果
        """

    def compile_single_op(self,
                         op_type: str,
                         inputs: List[TensorDesc],
                         outputs: List[TensorDesc],
                         output_file: str,
                         **kwargs) -> CompileResult:
        """编译单个算子

        Args:
            op_type: 算子类型
            inputs: 输入描述列表
            outputs: 输出描述列表
            output_file: 输出文件路径
            **kwargs: 其他编译选项

        Returns:
            编译结果
        """

    def convert_model_to_json(self,
                             model_file: str,
                             json_file: str,
                             framework: Optional[FrameworkType] = None) -> bool:
        """模型转JSON

        Args:
            model_file: 模型文件路径
            json_file: JSON文件路径
            framework: 框架类型（可选）

        Returns:
            是否转换成功
        """

    def convert_json_to_model(self,
                             json_file: str,
                             model_file: str) -> bool:
        """JSON转模型

        Args:
            json_file: JSON文件路径
            model_file: 模型文件路径

        Returns:
            是否转换成功
        """

    def get_model_info(self, model_file: str) -> ModelInfo:
        """获取模型信息

        Args:
            model_file: 模型文件路径

        Returns:
            模型信息
        """

    def finalize(self):
        """清理编译环境"""


# 编译选项类
class CompileOptions:
    """编译选项配置类"""

    # 输入相关
    input_format: str = "ND"
    input_shape: Dict[str, List[int]] = {}
    input_shape_range: Dict[str, List[Tuple[int, int]]] = {}
    dynamic_batch_size: Optional[str] = None
    dynamic_image_size: Optional[str] = None
    dynamic_dims: Optional[str] = None

    # 输出相关
    output_nodes: Dict[str, int] = {}
    output_type: str = "FP32"

    # 精度相关
    precision_mode: str = "force_fp16"
    precision_mode_v2: Optional[str] = None
    op_select_implmode: str = "high_performance"

    # 优化相关
    buffer_optimize: str = "l2_optimize"
    enable_compress_weight: bool = False
    disable_reuse_memory: bool = False

    # 设备相关
    soc_version: str = "Ascend310"

    # 调试相关
    op_debug_level: int = 0
    debug_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, str]:
        """转换为字典"""
        ...


# 编译结果类
@dataclass
class CompileResult:
    """编译结果"""
    success: bool
    output_file: str
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    build_time: float = 0.0
    model_size: int = 0


# 模型信息类
@dataclass
class ModelInfo:
    """模型信息"""
    model_name: str
    model_version: str
    input_nodes: List[NodeInfo]
    output_nodes: List[NodeInfo]
    op_count: int
    memory_size: int
```

### 5.2 枚举类型定义

```python
from enum import IntEnum

class FrameworkType(IntEnum):
    """框架类型"""
    CAFFE = 0
    MINDSPORE = 1
    TENSORFLOW = 3
    ONNX = 5
    RESERVED = -1


class RunMode(IntEnum):
    """运行模式"""
    GEN_OM_MODEL = 0          # 生成离线模型
    MODEL_TO_JSON = 1         # 转换为JSON
    ONLY_PRE_CHECK = 3        # 仅预检查
    PBTXT_TO_JSON = 5         # pbtxt转JSON
    DISPLAY_OM_INFO = 6       # 显示模型信息
    GEN_OM2_MODEL = 7         # 转换为OM2


class PrecisionMode(IntEnum):
    """精度模式"""
    FORCE_FP16 = 0
    FORCE_FP32 = 1
    CUBE_FP16_IN_FP32_OUT = 2
    ALLOW_MIX_PRECISION = 3
    ALLOW_FP32_TO_FP16 = 4


class TensorFormat(IntEnum):
    """张量格式"""
    NCHW = 0
    NHWC = 1
    ND = 2
    NC1HWC0 = 3
    FRACTAL_Z = 4
```

### 5.3 使用示例

```python
import ge.atc as atc

# 创建编译器
compiler = atc.ATCCompiler()

# 初始化
options = atc.CompileOptions()
options.soc_version = "Ascend310P"
options.precision_mode = "allow_mix_precision"
options.input_shape = {"input": [1, 3, 224, 224]}
options.output_nodes = {"output": 0}

compiler.initialize({
    "ge.socVersion": "Ascend310P"
})

# 编译ONNX模型
result = compiler.compile_model(
    model_file="resnet50.onnx",
    output_file="resnet50.om",
    framework=atc.FrameworkType.ONNX,
    options=options
)

if result.success:
    print(f"编译成功！模型文件: {result.output_file}")
    print(f"模型大小: {result.model_size} bytes")
else:
    print(f"编译失败: {result.error_message}")

# 编译单算子
from ge import TensorDesc, DataType

inputs = [TensorDesc(DataType.FLOAT16, [1, 3, 224, 224])]
outputs = [TensorDesc(DataType.FLOAT16, [1, 1000])]

result = compiler.compile_single_op(
    op_type="Conv2D",
    inputs=inputs,
    outputs=outputs,
    output_file="conv2d.om",
    options=options
)

# 获取模型信息
info = compiler.get_model_info("resnet50.om")
print(f"模型名称: {info.model_name}")
print(f"算子数量: {info.op_count}")

# 清理
compiler.finalize()
```

---

## 六、C++ API封装实现方案

### 6.1 封装层次结构

```
Python层 (atc.py)
    ↓
pybind11绑定层 (atc_bindings.cc)
    ↓
C++ API层 (omg.h, ge_generator.h, ge_ir_build.h)
```

### 6.2 核心API映射表

| Python API | C++ API | 说明 |
|-----------|---------|------|
| `ATCCompiler.initialize` | `GELib::Initialize` + `GeGenerator::Initialize` | 初始化编译环境 |
| `ATCCompiler.compile_model` | `ParseGraph` + `GenerateOfflineModel` | 编译模型 |
| `ATCCompiler.compile_single_op` | `BuildSingleOpModel` | 单算子编译 |
| `ATCCompiler.convert_model_to_json` | `ConvertOm` / `ConvertFwkModelToJson` | 模型转JSON |
| `ATCCompiler.get_model_info` | `PrintModelInfo` | 获取模型信息 |
| `ATCCompiler.finalize` | `GeGenerator::Finalize` + `GELib::Finalize` | 清理环境 |

### 6.3 错误处理方案

```python
class ATCError(Exception):
    """ATC基础异常类"""
    pass

class CompileError(ATCError):
    """编译错误"""
    pass

class ParseError(ATCError):
    """解析错误"""
    pass

class ValidationError(ATCError):
    """参数验证错误"""
    pass
```

### 6.4 内存管理方案

使用pybind11的智能指针自动管理：

```cpp
// pybind11绑定示例
PYBIND11_MODULE(atc_core, m) {
    // 绑定GeGenerator
    py::class_<ge::GeGenerator>(m, "GeGenerator")
        .def(py::init<>())
        .def("initialize", py::overload_cast<const std::map<std::string, std::string>&>(
            &ge::GeGenerator::Initialize))
        .def("finalize", &ge::GeGenerator::Finalize)
        .def("generate_offline_model", &ge::GeGenerator::GenerateOfflineModel,
             py::arg("graph"),
             py::arg("file_name_prefix"),
             py::arg("inputs") = std::vector<ge::GeTensor>{},
             py::arg("om_format") = ge::OfflineModelFormat::OM_FORMAT_DEFAULT);

    // 绑定Graph
    py::class_<ge::Graph>(m, "Graph")
        .def(py::init<const std::string&>())
        .def("get_name", &ge::Graph::GetName)
        .def("set_name", &ge::Graph::SetName);

    // 绑定OmgContext
    py::class_<ge::OmgContext>(m, "OmgContext")
        .def(py::init<>())
        .def_readwrite("format", &ge::OmgContext::format)
        .def_readwrite("input_dims", &ge::OmgContext::input_dims)
        .def_readwrite("dynamic_batch_size", &ge::OmgContext::dynamic_batch_size);
}
```

---

## 七、实现优先级

### 7.1 第一阶段：核心编译功能

- [ ] ATCCompiler基础类
- [ ] 模型解析（ParseGraph）
- [ ] 模型编译（GenerateOfflineModel）
- [ ] 基本编译选项支持
- [ ] 错误处理

**预估工作量**：中等

### 7.2 第二阶段：完整选项支持

- [ ] 所有ATC编译选项
- [ ] 动态shape支持
- [ ] 精度模式配置
- [ ] 优化选项配置

**预估工作量**：中等

### 7.3 第三阶段：高级功能

- [ ] 单算子编译
- [ ] 模型格式转换
- [ ] 模型信息查询
- [ ] 编译缓存

**预估工作量**：小

### 7.4 第四阶段：增强功能

- [ ] 异步编译
- [ ] 进度回调
- [ ] 编译日志详细化
- [ ] 性能分析

**预估工作量**：小

---

## 八、依赖关系

### 8.1 需要封装的核心头文件

```
inc/framework/omg/omg.h
inc/framework/omg/omg_inner_types.h
inc/framework/generator/ge_generator.h
inc/external/ge/ge_ir_build.h
inc/external/ge/ge_api_types.h
graph/graph.h
graph/ge_tensor.h
graph/types.h
```

### 8.2 依赖的库

```
ge_compiler (GE编译器库)
ge_common (GE公共库)
graph (图库)
metadef (元数据定义)
protobuf (Protobuf库)
json (JSON库)
```

---

## 九、注意事项

### 9.1 兼容性考虑

1. **ABI稳定性**：使用pybind11时需要注意C++ ABI兼容性
2. **版本匹配**：确保Python API版本与CANN版本匹配
3. **线程安全**：编译器类是否支持多线程使用

### 9.2 性能考虑

1. **初始化开销**：首次初始化较重，考虑复用编译器实例
2. **内存占用**：大型模型编译可能占用大量内存
3. **编译时间**：提供进度回调或异步编译选项

### 9.3 安全考虑

1. **路径验证**：验证输入文件路径，防止路径遍历
2. **资源限制**：限制并发编译数量
3. **错误信息**：避免暴露敏感信息

---

## 十、总结

### 10.1 关键发现

1. **ATC功能完整**：ATC提供了完整的离线编译功能，所有必要API都已存在
2. **当前缺失**：GE当前Python API**不包含ATC编译功能**，需要新增
3. **封装可行**：使用pybind11可以高效地封装ATC的C++ API
4. **架构清晰**：ATC使用分层架构，封装难度中等

### 10.2 建议实现路径

1. **第一步**：创建`atc` Python模块，使用pybind11绑定核心API
2. **第二步**：实现`ATCCompiler`类，提供基本编译功能
3. **第三步**：逐步添加所有ATC选项支持
4. **第四步**：添加高级功能（异步、进度回调等）

### 10.3 文件结构建议

```
api/python/atc/
├── CMakeLists.txt
├── atc_core.cc              # pybind11主模块
├── atc_compiler.cc          # 编译器绑定
├── atc_types.cc             # 类型绑定
└── atc_options.cc           # 选项绑定

api/python/atc/ge/atc/
├── __init__.py              # 模块入口
├── compiler.py              # 编译器Python类
├── options.py               # 选项类
├── types.py                 # 类型定义
└── exceptions.py            # 异常定义
```

---

## 附录

### A. 完整API清单

按字母顺序排列的需要封装的C++ API：

1. `aclgrphBuildInitialize`
2. `aclgrphBuildFinalize`
3. `aclgrphBuildModel`
4. `aclgrphSaveModel`
5. `aclgrphGenerateForOp`
6. `aclgrphSetOpAttr`
7. `aclgrphGetIRVersion`
8. `ConvertOm`
9. `ConvertPbtxtToJson`
10. `ConvertFwkModelToJson`
11. `InitDomiOmgContext`
12. `ParseGraph`
13. `SetOutputNodeInfo`
14. `DumpInfershapeJson`
15. `CheckParamForAirInput`
16. `GELib::Initialize`
17. `GELib::GetInstance`
18. `GELib::Finalize`
19. `GeGenerator::GetInstance`
20. `GeGenerator::Initialize`
21. `GeGenerator::Finalize`
22. `GeGenerator::GenerateOfflineModel`
23. `GeGenerator::GenerateOnlineModel`
24. `GeGenerator::BuildSingleOpModel`

### B. 参考资料

- GE代码库路径：`/home/gengc/code/open_source/ge_1226_open_source/`
- ATC主入口：`api/atc/main.cc`
- OMG API：`inc/framework/omg/omg.h`
- GeGenerator API：`inc/framework/generator/ge_generator.h`
- ACL Graph Build API：`inc/external/ge/ge_ir_build.h`
- 现有Python API：`api/python/ge/`

---

**文档版本**：1.0
**生成日期**：2025-03-14
**分析工具**：Claude Code
