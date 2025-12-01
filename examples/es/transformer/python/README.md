# esb_sample_transformer

## 简介
es构图示例，旨在帮助构图开发者快速上手关于python版transformer的构图方式
## 1、使用方法

### 1.1、准备工作
```
**准备cann包**
```
### 1.2 python构建图并执行

除了基本的图构建和dump功能外，esb_sample还支持构建图并实际执行计算。

```bash
$ bash run_sample.sh -t sample_and_run_python
```
该命令会：
1. 自动生成ES接口
2. 编译sample程序
3. 运行图并输出计算结果

执行成功后会看到：
```bash
[Success] sample_and_run_python 执行成功，pbtxt和data输出dump 已生成在当前目录
```

### 1.3 日志打印
可执行程序执行过程中如果需要日志打印来辅助定位，可以在bash run_sample.sh之前设置如下环境变量来让日志打印到屏幕
```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1 #日志打印到屏幕
export ASCEND_GLOBAL_LOG_LEVEL=0 #日志级别为debug级别
```
### 1.4、图编译流程中DUMP图
可执行程序执行过程中，如果需要DUMP图来辅助定位图编译流程，可以在bash run_sample.sh之前设置如下环境变量来DUMP图到执行路径下
```bash
export DUMP_GE_GRAPH=2 
```
## 2、主要代码介绍
```angular2html
python/
├── src/
|   └── make_transformer_graph.cpp  #sample文件
├── run_sample.sh                  # 程序主入口
```
## 3、核心概念介绍

### 3.1、构图步骤如下：
- 创建图构建器（用于提供构图所需的上下文、工作空间及构建相关方法）
- 添加中间节点（中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接）
- 添加中间节点（中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接）
- 设置图输出（明确图的输出节点，作为计算结果的终点）
