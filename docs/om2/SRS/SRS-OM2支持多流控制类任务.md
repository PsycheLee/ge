# SRS-OM2支持多流控制类任务

## 摘要

OM2 支持多流控制类任务，包括事件记录、事件等待、流切换、流激活、Label跳转等。这些控制类任务用于实现流之间的同步与跳转，是静态Shape场景下多分支执行的关键能力。

## 背景现状

当前 OM2 模型已支持静态 Shape 场景下部分task的模型转换与执行，需补全task。

流控制类任务主要实现以下功能：
- **事件同步**：通过 EVENT_RECORD 和 EVENT_WAIT 实现跨流的同步等待
- **流切换**：通过 STREAM_SWITCH 实现基于条件的流切换
- **流激活**：通过 STREAM_ACTIVE 实现目标流的激活
- **Label跳转**：通过 LABEL_SET、STREAM_LABEL_SWITCH_BY_INDEX、STREAM_LABEL_GOTO 实现基于 Label 的跳转控制
- **通知同步**：通过 NOTIFY_RECORD 和 NOTIFY_WAIT 实现通知机制

## 设计目标

- **目标一**：完整支持所有流控制类 Task 类型的 OM2 codegen
- **目标二**：确保 OM2 流控制任务与现有 OM 模型功能对等

## 整体设计

### 支持的 Task 类型

| Task 类型 | 功能说明 | 调用接口 | 实现文件 |
|-----------|----------|----------|----------|
| MODEL_TASK_EVENT_RECORD | 事件记录 | rtEventRecord | event_record_task_code_generator.cc |
| MODEL_TASK_EVENT_WAIT | 事件等待与重置 | rtStreamWaitEvent, rtEventReset | event_wait_task_code_generator.cc |
| MODEL_TASK_STREAM_SWITCH | 条件流切换 | rtStreamSwitchEx | stream_switch_task_code_generator.cc |
| MODEL_TASK_STREAM_ACTIVE | 流激活 | rtStreamActive | stream_active_task_code_generator.cc |
| MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX | 基于索引的 Label 切换 | rtLabelSwitchByIndex | label_switch_by_index_task_code_generator.cc |
| MODEL_TASK_STREAM_LABEL_GOTO | Label Goto 跳转 | rtLabelSwitchByIndex | label_goto_ex_task_code_generator.cc |
| MODEL_TASK_LABEL_SET | Label 设置 | rtLabelSet | label_set_task_code_generator.cc |
| MODEL_TASK_NOTIFY_RECORD | 通知记录 | rtNotifyRecord | notify_record_task_code_generator.cc |
| MODEL_TASK_NOTIFY_WAIT | 通知等待 | rtNotifyWait | notify_wait_task_code_generator.cc |

### 架构设计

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

## 详细设计

参考静态图下发流程逻辑，在 OM2 场景下，生成对应 task 的 codegen 代码。

### MODEL_TASK_EVENT_RECORD

该task调用rtEventRecord接口，入参为event、stream。

event组装：从task_def.event_id()获取eventId，在model的event_list中根据eventId获取对应的event。
stream组装：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/event_record_task_info.cc

### MODEL_TASK_EVENT_WAIT

该task调用rtStreamWaitEvent和rtEventReset接口，实现流同步等待和事件重置。

event组装：从task_def.event_id()获取eventId，在model的event_list中根据eventId获取对应的event。
stream组装：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/event_wait_task_info.cc

### MODEL_TASK_STREAM_SWITCH

该task调用rtStreamSwitchEx接口，实现条件流切换。

入参包括：
- input_ptr: 输入数据指针
- cond: 切换条件（RT_EQUAL）
- value_ptr: 切换阈值
- true_stream: 条件满足时切换到的目标流
- stream: 当前流
- data_type: 数据类型

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/stream_switch_task_info.cc

### MODEL_TASK_STREAM_ACTIVE

该task调用rtStreamActive接口，实现流激活。

active_stream：从ATTR_NAME_ACTIVE_STREAM_LIST属性获取，index通过flowctrl_index确定。
stream组装：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/stream_active_task_info.cc

### MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX

该task调用rtLabelSwitchByIndex接口，实现基于索引的Label切换。

入参：
- index_value: 切换索引输入，根据op_desc计算输入地址
- branch_max: 从task_def.label_switch_by_index().label_max()获取
- args: 依据ATTR_NAME_LABEL_SWITCH_LIST属性获取label索引，从label_list中获取对应label
- stream：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/label_switch_by_index_task_info.cc

### MODEL_TASK_STREAM_LABEL_GOTO

该task调用rtLabelSwitchByIndex接口，实现Goto跳转。

入参：
- index_value: 动态分配内存，初始化为0
- branch_max: 固定值1
- args: 依据ATTR_NAME_LABEL_SWITCH_INDEX属性获取label索引，从label_list中获取
- stream：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/label_goto_ex_task_info.cc

### MODEL_TASK_LABEL_SET

该task调用rtLabelSet接口，实现Label设置。

入参：
- label: 从op_desc中获取ATTR_NAME_LABEL_SWITCH_INDEX属性值，在label_list中获取对应label
- stream：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/label_set_task_info.cc

### MODEL_TASK_NOTIFY_RECORD

该task调用rtNotifyRecord接口，实现通知记录。

notify组装：从task_def.notify_id()获取notifyId，在model的notify_list中根据notifyId获取对应的notify;如果是通信相关task，则通过hcom group获取。
stream组装：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/notify_record_task_info.cc

### MODEL_TASK_NOTIFY_WAIT

该task调用rtNotifyWait接口，实现通知等待。

notify组装：从task_def.notify_id()获取notifyId，在model的notify_list中根据notifyId获取对应的notify;如果是通信相关task，则通过hcom group获取。
stream组装：从task_def.stream_id()获取streamId，在model的stream_list中根据streamId获取对应的stream。

实现参考：runtime/v1/graph/load/model_manager/task_info/rts/notify_wait_task_info.cc