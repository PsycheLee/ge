# SRS-OM2支持多流控制类任务

## 1. 概述

OM2（Offline Model 2）是 GE 的离线模型执行器，支持多流控制类任务，包括事件记录、事件等待、流切换、流激活、Label跳转等。这些控制类任务用于实现流之间的同步与跳转，是静态Shape场景下多分支执行的关键能力。

## 2. 背景与现状

### 2.1 背景

当前 OM2 模型已支持静态 Shape 场景下部分task的模型转换与执行，需补全流控制类task以满足多分支执行场景的需求。

### 2.2 现状分析

流控制类任务主要实现以下功能：

| 功能类别 | Task 类型 | 功能说明 |
|----------|-----------|----------|
| 事件同步 | EVENT_RECORD / EVENT_WAIT | 通过 EVENT_RECORD 和 EVENT_WAIT 实现跨流的同步等待 |
| 流切换 | STREAM_SWITCH | 通过 STREAM_SWITCH 实现基于条件的流切换 |
| 流激活 | STREAM_ACTIVE | 通过 STREAM_ACTIVE 实现目标流的激活 |
| Label跳转 | LABEL_SET / STREAM_LABEL_SWITCH_BY_INDEX / STREAM_LABEL_GOTO | 通过 LABEL_SET、STREAM_LABEL_SWITCH_BY_INDEX、STREAM_LABEL_GOTO 实现基于 Label 的跳转控制 |
| 通知同步 | NOTIFY_RECORD / NOTIFY_WAIT | 通过 NOTIFY_RECORD 和 NOTIFY_WAIT 实现通知机制 |

## 3. 功能需求

### 3.1 接口需求

各 Task 类型对应调用接口如下：

| Task 类型 | 功能说明 | 调用接口 | 实现文件 |
|-----------|----------|----------|----------|
| MODEL_TASK_EVENT_RECORD | 事件记录 | aclrtEventRecord | event_record_task_code_generator.cc |
| MODEL_TASK_EVENT_WAIT | 事件等待与重置 | rtStreamWaitEvent, rtEventReset | event_wait_task_code_generator.cc |
| MODEL_TASK_STREAM_SWITCH | 条件流切换 | rtStreamSwitchEx | stream_switch_task_code_generator.cc |
| MODEL_TASK_STREAM_ACTIVE | 流激活 | rtStreamActive | stream_active_task_code_generator.cc |
| MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX | 基于索引的 Label 切换 | aclrtLabelSwitchByIndex | label_switch_by_index_task_code_generator.cc |
| MODEL_TASK_STREAM_LABEL_GOTO | Label Goto 跳转 | aclrtLabelSwitchByIndex | label_goto_ex_task_code_generator.cc |
| MODEL_TASK_LABEL_SET | Label 设置 | aclrtLabelSet | label_set_task_code_generator.cc |
| MODEL_TASK_NOTIFY_RECORD | 通知记录 | aclrtNotifyRecord | notify_record_task_code_generator.cc |
| MODEL_TASK_NOTIFY_WAIT | 通知等待 | aclrtWaitAndResetNotify | notify_wait_task_code_generator.cc |

## 4. 架构设计

### 4.1 系统架构

```mermaid
graph TD
    subgraph Codegen层
        TaskCodeGenerator
    end
    
    subgraph TaskCodeGenerator层
        EventRecordTaskCodeGenerator
        EventWaitTaskCodeGenerator
        StreamSwitchTaskCodeGenerator
        StreamActiveTaskCodeGenerator
        LabelSwitchByIndexTaskCodeGenerator
        LabelGotoExTaskCodeGenerator
        LabelSetTaskCodeGenerator
        NotifyRecordTaskCodeGenerator
        NotifyWaitTaskCodeGenerator
    end
    
    subgraph Runtime层
        rtEventRecord
        rtStreamWaitEvent
        rtStreamSwitchEx
        rtStreamActive
        rtLabelSwitchByIndex
        rtLabelSet
        rtNotifyRecord
        rtNotifyWait
    end
    
    TaskCodeGenerator --> EventRecordTaskCodeGenerator
    TaskCodeGenerator --> EventWaitTaskCodeGenerator
    TaskCodeGenerator --> StreamSwitchTaskCodeGenerator
    TaskCodeGenerator --> StreamActiveTaskCodeGenerator
    TaskCodeGenerator --> LabelSwitchByIndexTaskCodeGenerator
    TaskCodeGenerator --> LabelGotoExTaskCodeGenerator
    TaskCodeGenerator --> LabelSetTaskCodeGenerator
    TaskCodeGenerator --> NotifyRecordTaskCodeGenerator
    TaskCodeGenerator --> NotifyWaitTaskCodeGenerator
    
    EventRecordTaskCodeGenerator --> rtEventRecord
    EventWaitTaskCodeGenerator --> rtStreamWaitEvent
    StreamSwitchTaskCodeGenerator --> rtStreamSwitchEx
    StreamActiveTaskCodeGenerator --> rtStreamActive
    LabelSwitchByIndexTaskCodeGenerator --> rtLabelSwitchByIndex
    LabelGotoExTaskCodeGenerator --> rtLabelSwitchByIndex
    LabelSetTaskCodeGenerator --> rtLabelSet
    NotifyRecordTaskCodeGenerator --> rtNotifyRecord
    NotifyWaitTaskCodeGenerator --> rtNotifyWait
```

### 4.2 模块设计

参考静态图下发流程逻辑，在 OM2 场景下，生成对应 task 的 codegen 代码。

## 5. 详细设计

### 5.1 MODEL_TASK_EVENT_RECORD

**功能说明**：该task调用rtEventRecord接口，入参为event、stream。

**参数组装**：
- **event组装**：从task_def.event_id()获取eventId，在model的event_list中根据eventId获取对应的event。
- **stream组装**：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/event_record_task_info.cc

---

### 5.2 MODEL_TASK_EVENT_WAIT

**功能说明**：该task调用rtStreamWaitEvent和rtEventReset接口，实现流同步等待和事件重置。

**参数组装**：
- **event组装**：从task_def.event_id()获取eventId，在model的event_list中根据eventId获取对应的event。
- **stream组装**：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/event_wait_task_info.cc

---

### 5.3 MODEL_TASK_STREAM_SWITCH

**功能说明**：该task调用rtStreamSwitchEx接口，实现条件流切换。

**参数说明**：

| 参数 | 说明 |
|------|------|
| input_ptr | 输入数据指针 |
| cond | 切换条件（RT_EQUAL） |
| value_ptr | 切换阈值 |
| true_stream | 条件满足时切换到的目标流 |
| stream | 当前流 |
| data_type | 数据类型 |

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/stream_switch_task_info.cc

---

### 5.4 MODEL_TASK_STREAM_ACTIVE

**功能说明**：该task调用rtStreamActive接口，实现流激活。

**参数组装**：
- **active_stream**：从ATTR_NAME_ACTIVE_STREAM_LIST属性获取，index通过flowctrl_index确定。
- **stream组装**：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/stream_active_task_info.cc

---

### 5.5 MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX

**功能说明**：该task调用rtLabelSwitchByIndex接口，实现基于索引的Label切换。

**参数说明**：

| 参数 | 说明 |
|------|------|
| index_value | 切换索引输入，根据op_desc计算输入地址 |
| branch_max | 从task_def.label_switch_by_index().label_max()获取 |
| args | 依据ATTR_NAME_LABEL_SWITCH_LIST属性获取label索引，从label_list中获取对应label |
| stream | 从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream |

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/label_switch_by_index_task_info.cc

---

### 5.6 MODEL_TASK_STREAM_LABEL_GOTO

**功能说明**：该task调用rtLabelSwitchByIndex接口，实现Goto跳转。

**参数说明**：

| 参数 | 说明 |
|------|------|
| index_value | 动态分配内存，初始化为0 |
| branch_max | 固定值1 |
| args | 依据ATTR_NAME_LABEL_SWITCH_INDEX属性获取label索引，从label_list中获取 |
| stream | 从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream |

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/label_goto_ex_task_info.cc

---

### 5.7 MODEL_TASK_LABEL_SET

**功能说明**：该task调用rtLabelSet接口，实现Label设置。

**参数说明**：

| 参数 | 说明 |
|------|------|
| label | 从op_desc中获取ATTR_NAME_LABEL_SWITCH_INDEX属性值，在label_list中获取对应label |
| stream | 从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream |

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/label_set_task_info.cc

---

### 5.8 MODEL_TASK_NOTIFY_RECORD

**功能说明**：该task调用rtNotifyRecord接口，实现通知记录。

**参数组装**：
- **notify组装**：从task_def.notify_id()获取notifyId，在model的notify_list中根据notifyId获取对应的notify；如果是通信相关task，当前暂不支持。
- **stream组装**：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/notify_record_task_info.cc

---

### 5.9 MODEL_TASK_NOTIFY_WAIT

**功能说明**：该task调用rtNotifyWait接口，实现通知等待。

**参数组装**：
- **notify组装**：从task_def.notify_id()获取notifyId，在model的notify_list中根据notifyId获取对应的notify；如果是通信相关task，当前暂不支持。
- **stream组装**：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

**实现参考**：runtime/v1/graph/load/model_manager/task_info/rts/notify_wait_task_info.cc

## 6. 验收标准

### 6.1 功能验收

| 验收项 | 验收标准 |
|--------|----------|
| EVENT_RECORD | 事件记录任务能正确生成codegen代码，执行后事件状态正确 |
| EVENT_WAIT | 事件等待任务能正确实现流同步，事件重置功能正常 |
| STREAM_SWITCH | 条件流切换根据输入条件正确切换到目标流 |
| STREAM_ACTIVE | 流激活任务能正确激活目标流 |
| LABEL_SET | Label设置任务能正确设置Label |
| STREAM_LABEL_SWITCH_BY_INDEX | 基于索引的Label切换根据索引值正确跳转到对应Label |
| STREAM_LABEL_GOTO | Label Goto跳转能正确执行跳转 |
| NOTIFY_RECORD | 通知记录任务能正确记录通知 |
| NOTIFY_WAIT | 通知等待任务能正确实现通知同步 |