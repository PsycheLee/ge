# 样例使用指导

## 1、功能描述
本样例演示如何使用ES（Eager Style）算子构建TP（Tensor Parallel）图，包含PromptFlashAttention、HcomAllReduce集合通信、AddRmsNorm等操作，支持单机多卡TP并行计算。

## 2、目录结构
```angular2html
python/
├── src/
|   └── make_pfa_hcom_graph.py     // sample文件
├── rank_table/
|   └── rank_table_2p.json         // 2卡rank table配置
├── CMakeLists.txt                 // 编译脚本
├── README.md                      // README文件
├── run_sample.sh                  // 执行脚本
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

**重要前提：确保您的系统有至少2个可用的NPU设备（设备0和设备1）**

注：和 C/C++构图对比，Python构图需要额外添加 LD_LIBRARY_PATH 和 PYTHONPATH(参考sample中的配置方式)

**使用方法：**
```bash
bash run_sample.sh -t sample_and_run_python
```

该命令会：
1. 自动生成ES接口
2. 编译sample程序
3. dump图到当前目录
4. 在设备0和设备1上并行运行TP图

**注意事项：**
- 本示例固定使用NPU设备0和设备1，这与 `rank_table/rank_table_2p.json` 配置文件对应
- 如需使用其他设备（如2,3或4,5），请手动修改 `rank_table_2p.json` 文件中的 `device_id` 和 `device_ip`

执行成功后会看到：
```
[Success] sample 执行成功, pbtxt dump 已生成在当前目录。该文件以 ge_onnx_ 开头，可以在 netron 中打开显示
```

#### 输出文件说明

执行成功后会在当前目录生成以下文件：
- `ge_onnx_MakePfaHcomGraph.pbtxt` - 图结构的protobuf文本格式，可用netron查看
- `logs/python_deviceid_*_timestamp_*.log` - 每个设备的执行日志
- `PfaHcomTP_*.data` - 输出tensor数据文件

### 3.3、日志打印
可执行程序执行过程中如果需要日志打印来辅助定位，可以在bash run_sample.sh -t sample_and_run_python之前设置如下环境变量来让日志打印到屏幕
```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1 #日志打印到屏幕
export ASCEND_GLOBAL_LOG_LEVEL=0 #日志级别为debug级别
```

### 3.4、图编译流程中DUMP图
可执行程序执行过程中，如果需要DUMP图来辅助定位图编译流程，可以在bash run_sample.sh -t sample_and_run_python之前设置如下环境变量来DUMP图到执行路径下
```bash
export DUMP_GE_GRAPH=2
```

## 4、核心概念介绍

### 4.1、构图步骤如下：
- 创建图构建器(用于提供构图所需的上下文、工作空间及构建相关方法)
- 添加起始节点(起始节点指无输入依赖的节点，通常包括图的输入(如 Data 节点)和权重常量(如 Const 节点))
- 添加中间节点(中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接)
- 设置图输出(明确图的输出节点，作为计算结果的终点)

### 4.2、多卡运行关键概念

**`rankId` vs `deviceId`：**
- `RANK_ID`：逻辑进程编号（从 0 开始），在 rank_table 中定义，用于 HCCL 集合通信
- `DEVICE_ID`：物理设备 ID（0-7），标识具体的 NPU 卡
- 本示例中，RANK_ID 和 DEVICE_ID 都固定为 0 和 1
- RANK_ID 必须与 rank_table 中的 rank_id 对应，DEVICE_ID 必须与 rank_table 中的 device_id 匹配

**环境变量说明：**
运行多卡示例时，脚本会自动设置以下环境变量：
- `RANK_ID`：逻辑进程编号（本示例中为 0 或 1）
- `DEVICE_ID`：物理设备ID（本示例中为 0 或 1）
- `RANK_TABLE_FILE`：rank table 配置文件路径（指向 `rank_table/rank_table_2p.json`）

**GE 初始化配置：**
```python
config = {
    "ge.exec.deviceId": str(device_id),           # 来自环境变量 DEVICE_ID
    "ge.graphRunMode": "0",                       # 1: 单算子模式 (多卡需要使用1)
    "ge.exec.rankTableFile": rank_table_file,     # 来自环境变量 RANK_TABLE_FILE
    "ge.exec.rankId": rank_id                     # 来自环境变量 RANK_ID
}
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
```python
# 1. 创建图构建器
builder = GraphBuilder("MakePfaHcomGraph")

# 2. 批量创建输入节点并转换为FP16
input_configs = [
    ("query", [2, 128, 512]),
    ("key", [2, 128, 512]),
    # ... 其他输入
]
for idx, (name, shape) in enumerate(input_configs):
    input_fp32 = builder.create_input(index=idx, name=name,
                                       data_type=DataType.DT_FLOAT, shape=shape)
    inputs_fp16.append(Cast(input_fp32, dst_type=DataType.DT_FLOAT16))

# 3. 构建算子链路
pfa_output = PromptFlashAttention(query_fp16, key_fp16, value_fp16, ...)
reshape_output = Reshape(pfa_output, reshape_shape)
mm_output = BatchMatMul(reshape_output, mm_x2_fp16)
hcom_output = HcomAllReduce(mm_output, "sum", "hccl_world_group")
cast_output = Cast(hcom_output, dst_type=DataType.DT_FLOAT16)
arn_output = AddRmsNorm(arn_x1_fp16, cast_output, arn_gamma_fp16)

# 4. 设置输出节点
builder.set_graph_output(mm_output_fp32, 0)
builder.set_graph_output(hcom_output_fp32, 1)
builder.set_graph_output(arn_output_fp32, 2)

# 5. 构建图
return builder.build_and_reset()
```
