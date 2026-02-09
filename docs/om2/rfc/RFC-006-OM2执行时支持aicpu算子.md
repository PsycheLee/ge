# OM2 执行时支持 AI CPU 算子
## 摘要
## 动机
### 背景
### 目标
## 详细设计

### AI CPU 算子的 args 结构
![alt text](aicpuArgs.png)

### args组装

AI CPU 的args组装需要预先从task_info中获取args和kernel_ext_info字段并在此基础上刷新数据。

### ExtInfo组装
ExtInfo 的组装需在执行时临时分配 device 内存，拷贝kernel_ext_info,并刷新数据，伪代码如下：
```
```
ExtInfo 的 device 内存地址需刷新至AicpuParamHead的extInfoAddr段。

### ioAddrs组装
ioAddrs 需要组装算子的输入输出地址信息，可在codegen构建出，与 aicore 算子的 ioAddrs 组装一致。 

## 实现计划

### 阶段一：支持AI CPU 和 CUST AI CPU 静态图下发和执行能力（2026/02/01~2026/03/30）
- [ ] task 组装、下发和执行

### 阶段二：完整支持AI CPU 和 CUST AI CPU 静态图能力（2026/03/30~2026/06/30）
- [ ] 外置权重
- [ ] 静态下沉