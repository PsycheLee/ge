# SRS: aicore args_formate 补充适配

## 1. 概述

OM2 已适配部分 args_format, 本方案拟全面支持离线场景的 aicore task下发。

## 2. aicore task下发核心流程分析

### 2.1 核心业务流程

ParseTaskRunParam：
1. 解析args_format
2. 计算 input_data_addrs, output_data_addrs, workspaces_addrs

Init:
1. AssembleIoByArgsFormat:组装args
    - INPUT_INSTANCE (已支持)
    - OUTPUT_INSTANCE (已支持)
    - INPUT_DESC (已支持)
    - OUTPUT_DESC (已支持)
    - INPUT (已支持)
    - OUTPUT (已支持)
    - WORKSPACE (已支持)
    - HIDDEN_INPUT
    - TILING
    - OVERFLOW_ADDR
    - PLACEHOLDER (已支持)
    - OP_TYPE
    - TILING_CONTEXT
    - CUSTOM_VALUE (已支持)
    - FFTS_ADDR
    - EVENT_ADDR
2. InitTVMTask


Distribute:
1. KernelLaunch：下发 task

### 2.2 函数解析
1. AssembleIoByArgsFormat-HIDDEN_INPUT
    - 区分 HCOM 还是 TILEFWK (已确认下线但代码还在)
    - 对于 TILEFWK, 调用 GetTileFwkHiddenInputs() 获取 context_addrs
    - 将 context_addrs[ir_idx] 组装进args
2. AssembleIoByArgsFormat-TILING (mix场景)
    - 获取 run_info 并拷贝tiling_data 到 tiling_data_addr_ ( is_soft_sync_op_ 适配算力切分，暂不支持)
    - 将 tiling_data_addr_ 组装进 args
3. AssembleIoByArgsFormat-OVERFLOW_ADDR
    - 该接口 配合dfx使用，需要一个 addr 组装进args，set接口目前看没被使用
4. AssembleIoByArgsFormat-OP_TYPE (tiling 下沉相关)
    - 获取 _tiling_context_addr
    - 将 _tiling_context_addr的op_type_addr 组装进args
5. AssembleIoByArgsFormat-TILING_CONTEXT
    - tiling 下沉相关流程
6. AssembleIoByArgsFormat-FFTS_ADDR
    - 调用 aclrtGetHardwareSyncAddr() 获取Cube Core、Vector Core之间的同步地址
    - 将地址组装进args
7. AssembleIoByArgsFormat-EVENT_ADDR
    - ir_idx 作为 mem_event_id
    - 维护 mem_event_id_mem_map_, 存储 mem_event_id 与 动态分配地址的关系

---

## 3. OM2 适配方案

共需适配 TILING 、 FFTS_ADDR 、 EVENT_ADDR 。

### 3.1 TILING

#### 适配挑战
1. tiling_data_addr_ 需要动态分配内存空间
2. 用到了 optiling::utils::OpRunInfo\optiling::SoftSyncOpRtParseAndTiling

#### 设计思路
1. 编译期，计算 is_separately_clean_task_
2. 编译期，通过 op_desc 获取 run_info, 序列化 tiling_data
3. 执行期，codegen 实现 tiling_data 的动态内存分配和 tiling_data 的反序列化
4. 执行期，args_format 适配将 tiling_data 的地址组装进args

### 3.2 FFTS_ADDR
#### 适配挑战
1. 需要调用 aclrt 接口动态获取实际地址
2. 动态组装 args
#### 设计思路
1. codegen 设计调用 aclrt接口，并组装到args中

### 3.3 EVENT_ADDR
#### 适配挑战
1. 需要维护 mem_event_id_mem_map_
2. 动态内存分配
#### 设计思路
1. Om2Model 维护这个 map
2. 单独实现 event_addr 的逻辑，分配内存并组装 args

### 3.4 空 args_format 场景
1. 执行期，args组装：input、output、workspace、tiling、overflow

---

## 4. 文件清单

### 4.1 修改文件
`base/common/om2/codegen/task_code_builder/fe/kernel_task_code_builder.cc`

### 4.2 OM2 新增依赖
无
---