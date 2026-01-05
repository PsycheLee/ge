# TP场景Python构图样例使用指导

## 1、功能描述
本样例展示了张量并行(Tensor Parallel)场景下的计算图构建，包含PromptFlashAttention + HCOM多卡通信 + AddRmsNorm等操作，旨在帮助构图开发者快速上手ES构图方式及TP场景下的多卡通信。

### 主要功能模块
1. **输入数据类型转换**: FP32 → FP16
2. **PromptFlashAttention**: Flash Attention计算
3. **Reshape**: 张量形状变换
4. **BatchMatMul**: 批量矩阵乘法
5. **HcomAllReduce**: 多卡AllReduce通信
6. **AddRmsNorm**: 带残差连接的RMS归一化
7. **输出数据类型转换**: FP16 → FP32

## 2、目录结构
```angular2html
python/
├── src/
|   └── make_pfa_hcom_graph.py     // TP场景sample文件
├── run_sample.sh                  // 执行脚本
├── CMakeLists.txt                 // 编译脚本
├── README.md                      // README文件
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

注：和 C/C++构图对比，Python构图需要额外添加 LD_LIBRARY_PATH 和 PYTHONPATH(参考sample中的配置方式)

#### 单卡模式（仅dump图）

只需运行下述命令即可完成清理、生成接口、构图和DUMP图（不执行HcomAllReduce）：
```bash
bash run_sample.sh -t sample_and_run_python
```
该命令会：
1. 自动生成ES接口
2. 编译sample程序
3. 生成dump图

**注意**：单卡模式下会执行图构建和导出，但在运行时会因HcomAllReduce需要多卡环境而失败。这是正常的，单卡模式主要用于验证图构建和导出ONNX功能。

#### 双卡模式（完整运行TP）

在双卡环境下运行完整的TP示例：
```bash
bash run_sample.sh -t sample_and_run_python_multi -d 0,1
```

参数说明：
- `-t sample_and_run_python_multi`: 指定多卡运行模式
- `-d 0,1`: 指定使用设备0和设备1（可以根据实际情况修改，如 `0,4`）

该命令会：
1. 自动生成ES接口
2. 编译sample程序
3. 配置HCCL通信环境
4. 在2个NPU设备上并行运行TP图
5. 等待所有设备任务完成

执行成功后会看到：
```
======================================
[Success] sample_and_run_python_multi 执行成功！
======================================
[Info] TP多卡并行执行完成
[Info] pbtxt图文件和data输出已生成在当前目录
[Info] 日志文件已保存到 logs/ 目录
[Info] dump文件夹: pid_*_deviceid_* (可选，用于调试)
======================================
```
#### 输出文件说明

**单卡模式输出**：
- `ge_onnx_*.pbtxt` - 图结构的protobuf文本格式，可用netron查看

**双卡模式输出**：
- `ge_onnx_*.pbtxt` - 图结构的protobuf文本格式
- `logs/python_deviceid_*_timestamp_*.log` - 每个设备的执行日志
- `pid_*_deviceid_*/` - GE图编译dump目录（可选，用于调试）
- 输出tensor数据文件

### 3.5、输入输出规格

#### 输入张量（共9个）
| 索引 | 名称 | 形状 | 数据类型 | 说明 |
|------|------|------|----------|------|
| 0 | query | [2, 128, 512] | FP32 | Query张量 |
| 1 | key | [2, 128, 512] | FP32 | Key张量 |
| 2 | value | [2, 128, 512] | FP32 | Value张量 |
| 3 | atten_mask | [2, 128, 128] | FP32 | 注意力掩码 |
| 4 | quant_scale2 | [1] | FP32 | 量化缩放因子 |
| 5 | quant_offset2 | [1] | FP32 | 量化偏移量 |
| 6 | mm_x2 | [2, 512, 512] | FP32 | 矩阵乘法权重 |
| 7 | arn_x1 | [2, 128, 512] | FP32 | AddRmsNorm输入 |
| 8 | arn_gamma | [512] | FP32 | RMS归一化参数 |

#### 输出张量（共3个）
| 索引 | 名称 | 形状 | 数据类型 | 说明 |
|------|------|------|----------|------|
| 0 | mm_output | [2, 128, 512] | FP32 | BatchMatMul输出 |
| 1 | hcom_output | [2, 128, 512] | FP32 | HcomAllReduce输出 |
| 2 | arn_output | [2, 128, 512] | FP32 | AddRmsNorm输出 |

### 3.3、日志打印
可执行程序执行过程中如果需要日志打印来辅助定位，可以在bash run_sample.sh -t sample_and_run_python之前设置如下环境变量来让日志打印到屏幕
```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1 #日志打印到屏幕
export ASCEND_GLOBAL_LOG_LEVEL=0 #日志级别为debug级别
```
### 3.4、图编译流程中DUMP图
可执行程序执行过程中，如果需要DUMP图来辅助定位图编译流程，可以在 bash run_sample.sh -t sample_and_run_python 之前设置如下环境变量来DUMP图到执行路径下
```bash
export DUMP_GE_GRAPH=2 
```

## 4、核心概念介绍

### 4.1、构图步骤如下：
- 创建图构建器(用于提供构图所需的上下文、工作空间及构建相关方法)
- 添加起始节点(起始节点指无输入依赖的节点，通常包括图的输入(如 Data 节点)和权重常量(如 Const 节点))
- 添加中间节点(中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接)
- 设置图输出(明确图的输出节点，作为计算结果的终点)

### 4.2、TP并行核心操作说明

#### PromptFlashAttention
- 注意力头数(num_heads): 8
- 缩放因子(scale_value): 1.0
- 输入布局(input_layout): "BSH" (Batch, Sequence, Hidden)
- 支持量化参数配置

#### HcomAllReduce多卡通信
- 规约操作: sum (求和)
- 通信组: "hccl_world_group"
- 用于TP场景下的张量切分后结果聚合

#### AddRmsNorm归一化
- 结合残差连接和RMS归一化
- 输出多个tensor(包括中间结果)

### 4.3、多卡运行环境要求

**必要条件**：
1. **至少2个可用的NPU设备** (使用 `npu-smi info` 查看)
2. **rank_table配置文件**: `rank_table/rank_table_2p.json` (已包含在示例中)
3. **HCCL通信环境**: 确保HCCL库已正确配置

**rank_table_2p.json配置示例**：
```json
{
  "server_count": "1",
  "version": "1.0",
  "status": "completed",
  "server_list": [
    {
      "device": [
        {"device_ip": "192.168.20.191", "device_id": "0", "rank_id": "0"},
        {"device_ip": "192.168.20.192", "device_id": "1", "rank_id": "1"}
      ],
      "server_id": "192.168.20.191",
      "host_nic_ip": "reserve"
    }
  ]
}
```

**环境变量**（脚本自动设置）：
- `RANK_TABLE_FILE`: rank_table配置文件路径
- `RANK_ID`: 当前进程的rank ID (0或1)
- `ASCEND_SLOG_PRINT_TO_STDOUT`: 日志输出到标准输出
- `ASCEND_GLOBAL_LOG_LEVEL`: 日志级别

### 4.4、注意事项

1. **IDE警告**: 代码中使用了`from ge.es.all import *`，IDE可能会提示算子"未定义"警告，这是正常现象。这些算子在运行时会正确导入，不影响执行。

2. **单卡限制**: 单卡模式下，HcomAllReduce算子会因为缺少通信环境而失败，这是预期行为。单卡模式仅用于验证图构建和导出功能。

3. **数据类型**: 输入使用FP32类型，图内部自动转换为FP16进行高效计算，输出转换回FP32保证精度。

4. **日志文件**: 双卡运行时，每个设备的日志会分别保存到 `logs/` 目录下，便于独立调试。

### 4.5、对比C++版本

本Python版本与C++版本(../cpp/src/make_pfa_hcom_graph.cpp)功能完全一致：

| 特性 | C++ | Python |
|------|-----|--------|
| 图结构 | 相同 | 相同 |
| 算子参数 | 相同 | 相同 |
| 输入输出规格 | 相同 | 相同 |
| 单卡运行 | `bash run_sample.sh -t sample` | `bash run_sample.sh -t sample_and_run_python` |
| 双卡运行 | `bash run_sample.sh -t sample_and_run -d 0,1` | `bash run_sample.sh -t sample_and_run_python_multi -d 0,1` |
| rank_table | 需要 | 需要 |
| API风格 | C++ | Python |
