# 样例使用指导

## 1、功能描述
本样例使用操作符重载进行构图，旨在帮助构图开发者快速理解操作符重载的定义。
与 `operator_overload` 不同，本目录在执行阶段使用 `Session.run_graph_with_stream_async` 接口。
本样例通过 [pyACL](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/appdevg/acldevg/aclpythondevg_0096.html) 完成设备设置和流管理。
关于异步执行更多信息，请参考 [异步执行](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/graph/graphdevg/atlasag_25_0035.html)。

## 2、目录结构
```angular2html
python/
├── src/
|   ├── make_add_graph.py                    // 默认 allocator 样例入口
|   └── make_add_graph_custom_allocator.py   // 自定义 allocator 样例入口
├── CMakeLists.txt          // 编译脚本
├── README.md               // README文件
├── run_sample.sh           // 执行脚本
```

## 3、使用方法
### 3.1、准备cann包
- 由于最新开发版本的 CANN 包没有提供 `pyACL`，`pyACL` 随官网正式发布的 CANN `toolkit` 和 `ops` 包提供，而官网正式发布包尚未提供 `Session.run_graph_with_stream_async` 的 Python 异步运行能力，因此当前执行本样例需要同时准备（待该能力正式发布，或后续 `pyACL` 直接集成到最新开发包后，本样例只需准备一套 CANN 安装包）：
  - 最新开发包，用于获取本样例依赖的最新 GE/Python 能力。通过安装指导 [环境准备](../../../../docs/build.md#2-安装软件包)正确安装最新版本 `toolkit` 和 `ops` 包
  - 官网正式发布的 CANN `toolkit` 和 `ops` 包，用于提供 `pyACL`。正式发布包可从 [CANN官网下载中心](https://www.hiascend.com/cann/download) 获取，选择最新版本CANN软件包进行安装
- 设置环境变量 (假设最新开发包安装在/usr/local/Ascend/，官网正式发布包安装在/usr/local/Ascend-release/)
```
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$PYTHONPATH:/usr/local/Ascend-release/cann/python/site-packages"
```
### 3.2、编译和执行
- 注：和 C/C++构图对比，Python构图需要额外添加 LD_LIBRARY_PATH 和 PYTHONPATH(参考sample中的配置方式)

本目录提供两个可选 target：

#### 3.2.1、默认 allocator 样例
```bash
bash run_sample.sh -t sample_and_run_python
```
该命令会：
1. 自动生成ES接口
2. 编译sample程序
3. 生成 dump 图并使用 GE 内置 allocator 异步执行该图

执行成功后会看到：
```
[Success] sample 执行成功，pbtxt dump 已生成在当前目录。该文件以 ge_onnx_ 开头，可以在 netron 中打开显示
```

#### 3.2.2、自定义 allocator 样例
```bash
bash run_sample.sh -t sample_and_run_python_custom_allocator
```
该命令在默认样例基础上，通过 `Session.register_external_allocator` 向 GE 注册一个自定义 allocator（`PrintingAllocator`）。该 allocator 继承 `ge.allocator.Allocator` 基类，在每次 `malloc`/`free` 时打印内存操作信息。

执行成功后，终端会出现以下格式的打印（每次图执行输出 Tensor 数量决定 malloc/free 的调用次数）：
```
[Info] 自定义 allocator 已注册到 stream
[PrintingAllocator] malloc: size=<字节数> bytes, addr=0x<设备内存地址>
[Info] 异步执行 Graph 成功！
[PrintingAllocator] free:  addr=0x<设备内存地址>, size=<字节数> bytes
[Info] 自定义 allocator 已注销
[Success] sample 执行成功，pbtxt dump 已生成在当前目录。该文件以 ge_onnx_ 开头，可以在 netron 中打开显示
```
> **验证要点**：若终端中出现 `[PrintingAllocator] malloc` 和 `[PrintingAllocator] free` 的打印，说明 GE 正确调用了自定义 allocator 完成输出内存的申请和释放。
#### 输出文件说明

执行成功后会在当前目录生成以下文件：
- `ge_onnx_*.pbtxt` - 图结构的protobuf文本格式，可用netron查看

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

### 4.2、操作符重载
**概念说明：**
操作符重载是 ES API 提供的语法糖，针对AI算子做语法封装，使构图代码更加简洁和直观

**构图 API 特点：**
- 操作符重载保持与函数调用相同的类型检查和约束
