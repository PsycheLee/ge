# 样例使用指导

## 1、功能描述
本样例演示如何使用ES（Eager Style）算子构建TP（Tensor Parallel）图，并在多个NPU设备上运行分布式计算。该示例包含HcomAllReduce集合通信算子，支持单机2卡TP并行。

## 2、目录结构
```angular2html
cpp/
├── src/
|   ├── CMakeLists.txt                // 编译脚本
|   ├── es_showcase.h                 // 头文件
|   └── make_pfa_hcom_graph.cpp       // sample文件
├── rank_table/
|   └── rank_table_2p.json            // 2卡rank table配置
├── CMakeLists.txt                    // 编译脚本
├── main.cpp                          // 程序主入口
├── README.md                         // README文件
├── run_sample.sh                     // 执行脚本
└── utils.h                           // 工具文件
```

## 3、使用方法

### 3.1、准备cann包
- 通过安装指导 [环境准备](../../../../README.md)正确安装`toolkit`包
- 设置环境变量 (假设包安装在/usr/local/Ascend/)
```
source /usr/local/Ascend/cann/set_env.sh
```
- 通过[安装指导](https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/quick_install.md)正确安装算子`ops`包 (ES依赖算子原型进行API生成), 并正确配置环境变量

### 3.2、编译和执行

只需运行下述命令即可完成清理、生成接口、构图和DUMP图：
```bash
bash run_sample.sh -t sample
```
当前 run_sample.sh 的行为是：先自动清理旧的 build，构建 sample并默认执行sample dump 。当看到如下信息，代表执行成功：
```
[Success] sample 执行成功，pbtxt dump 已生成在当前目录。该文件以 ge_onnx_ 开头，可以在 netron 中打开显示
```
执行成功后会在当前目录生成以下文件：
- `ge_onnx_MakePfaHcomGraph.pbtxt` - 图结构的protobuf文本格式，可用netron查看

#### 构建图并执行

**重要前提：确保您的系统有至少2个可用的NPU设备**

除了基本的图构建和dump功能外，本示例还支持在多卡上实际执行TP图。

```bash
bash run_sample.sh -t sample_and_run
```

该命令会：
1. 自动生成ES接口
2. 编译sample程序
3. 自动配置 rank table 和环境变量（`RANK_TABLE_FILE` 和 `RANK_ID`）
4. 在2个进程中并行运行图（每个进程对应一个 rank 和一个设备）
5. 使用HcomAllReduce进行卡间数据同步

**注意：** `run_sample.sh` 会自动设置正确的 `RANK_ID` 环境变量，无需手动配置。

执行成功后会看到：
```
[Success] Multi-device TP execution completed successfully
```

### 3.3、日志打印
可执行程序执行过程中如果需要日志打印来辅助定位，可以在bash run_sample.sh之前设置如下环境变量来让日志打印到屏幕
```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1 #日志打印到屏幕
export ASCEND_GLOBAL_LOG_LEVEL=0 #日志级别为debug级别
```

### 3.4、图编译流程中DUMP图
可执行程序执行过程中，如果需要DUMP图来辅助定位图编译流程，可以在 bash run_sample.sh -t sample_and_run 之前设置如下环境变量来DUMP图到执行路径下
```bash
export DUMP_GE_GRAPH=2
```

## 4、核心概念介绍

### 4.1、构图步骤如下：
- 创建图构建器(用于提供构图所需的上下文、工作空间及构建相关方法)
- 添加起始节点(起始节点指无输入依赖的节点，通常包括图的输入(如 Data 节点)和权重常量(如 Const 节点))
- 添加中间节点(中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接)
- 设置图输出(明确图的输出节点，作为计算结果的终点)

### 4.2、多卡运行环境变量

**程序参数说明：**

本示例的 main.cpp 接受以下参数：
```bash
# 用法1：导出图（无需环境变量）
./build/sample dump

# 用法2：运行多卡TP（需要环境变量）
./build/sample <device_id>
```

**必需环境变量（运行多卡时）：**
- `RANK_ID`：逻辑进程编号（0, 1, ...），用于 HCCL 集合通信
- `RANK_TABLE_FILE`：rank table 配置文件路径

**GE 初始化配置：**
```cpp
std::map<ge::AscendString, ge::AscendString> config = {
  {"ge.exec.deviceId", device_id},           // 物理设备ID，来自命令行参数
  {"ge.graphRunMode", "1"},
  {"ge.exec.rankTableFile", rank_table_file}, // 来自环境变量 RANK_TABLE_FILE
  {"ge.exec.rankId", rank_id}                 // 来自环境变量 RANK_ID
};
```

**关键点：`rankId` ≠ `deviceId`**
- `rankId`：逻辑进程编号（从 0 开始），在 rank_table 中定义，用于 HCCL 集合通信
- `deviceId`：物理设备 ID（0-7），标识具体的 NPU 卡
- 在设备 0,1 上运行时，恰好 rankId == deviceId
- 在设备 4,5 上运行时，rankId 仍为 0,1，但 deviceId 为 4,5

**手动运行示例：**

在设备 0,1 上运行：
```bash
# 终端1：Rank 0
export RANK_ID=0
export RANK_TABLE_FILE="./rank_table/rank_table_2p.json"
./build/sample 0

# 终端2：Rank 1
export RANK_ID=1
export RANK_TABLE_FILE="./rank_table/rank_table_2p.json"
./build/sample 1
```

在设备 4,5 上运行（rank_table 需配置 device_id 为 "4" 和 "5"）：
```bash
# 终端1：Rank 0 使用设备 4
export RANK_ID=0
export RANK_TABLE_FILE="./rank_table/rank_table_2p.json"
./build/sample 4

# 终端2：Rank 1 使用设备 5
export RANK_ID=1
export RANK_TABLE_FILE="./rank_table/rank_table_2p.json"
./build/sample 5
```

**Shell 脚本方式（多卡并行）：**
```bash
# 配置rank table
export RANK_TABLE_FILE="${CURR_DIR}/rank_table/rank_table_2p.json"

# 在Device 0上运行（Rank 0）
RANK_ID=0 ./build/sample 0 &
pid1=$!

# 在Device 1上运行（Rank 1）
RANK_ID=1 ./build/sample 1 &
pid2=$!

# 等待两个进程完成
wait $pid1 && wait $pid2
```

### 4.3、TP图结构说明

**算子链路：**
```
PromptFlashAttention → Reshape → BatchMatMul → HcomAllReduce → Cast → AddRmsNorm
```

各算子功能：
1. **PromptFlashAttention**: Flash Attention算子，用于高效的注意力计算
2. **Reshape**: 张量重塑为[2, 128, 512]
3. **BatchMatMul**: 批量矩阵乘法
4. **HcomAllReduce**: 集合通信算子（sum操作），用于多卡间数据同步
5. **Cast**: 数据类型转换为DT_FLOAT
6. **AddRmsNorm**: RMS归一化

**输入张量（9个）：**
- `query`: [2, 128, 512] - 查询张量
- `key`: [2, 128, 512] - 键张量
- `value`: [2, 128, 512] - 值张量
- `atten_mask`: [2, 128, 128] - 注意力掩码
- `quant_scale2`: [1] - 量化缩放因子
- `quant_offset2`: [1] - 量化偏移
- `mm_x2`: [2, 512, 512] - 矩阵乘法第二个输入
- `arn_x1`: [2, 128, 512] - AddRmsNorm第一个输入
- `arn_gamma`: [512] - RMS归一化的gamma参数

**输出张量（3个）：**
- BatchMatMul的输出
- HcomAllReduce的输出
- AddRmsNorm的y输出

**代码示例：**
```cpp
// 1. 创建图构建器
auto graph_builder = std::make_unique<EsGraphBuilder>("MakePfaHcomGraph");

// 2. 创建9个输入节点
auto query = graph_builder->CreateInput(0, "query", ge::DT_FLOAT, ge::FORMAT_ND, {2, 128, 512});
auto key = graph_builder->CreateInput(1, "key", ge::DT_FLOAT, ge::FORMAT_ND, {2, 128, 512});
// ... 其他输入

// 3. 构建算子链路
auto pfa_output = PromptFlashAttention(query, key, value, ...);
auto reshape_shape = graph_builder->CreateVector(std::vector<int64_t>{2, 128, 512});
auto reshape_output = Reshape(pfa_output, reshape_shape);
auto mm_output = BatchMatMul(reshape_output, mm_x2);
auto hcom_output = HcomAllReduce(mm_output, "sum", "hccl_world_group");
auto cast_output = Cast(hcom_output, 0);
auto arn_output = AddRmsNorm(arn_x1, cast_output, arn_gamma);

// 4. 设置输出节点
graph_builder->SetOutput(mm_output, 0);
graph_builder->SetOutput(hcom_output, 1);
graph_builder->SetOutput(arn_output.y, 2);

// 5. 构建图
return graph_builder->BuildAndReset();
```
