/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_INCLUDE_COMMON_ARGS_CHECKER_H_
#define AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_INCLUDE_COMMON_ARGS_CHECKER_H_
#include <string>
#include <set>
#include <sstream>
#include <iostream>
#include <cstdlib>
#include "graph/compute_graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
#include "stub/gert_runtime_stub.h"
#include "graph/load/model_manager/davinci_model.h"
#include "session/session_manager.h"
using namespace std;

extern ge::SessionManager *GetSessionManager();

namespace gert {
struct AddrSegment {
  uint64_t addr;
  uint64_t length;
  int64_t offset;
};

struct TaskInfo {
  rtModelTaskType_t task_type;
  ge::ccKernelType kernel_type;
};

class ArgsChecker {
 public:
  explicit ArgsChecker(ge::ComputeGraphPtr graph, const uint32_t graph_id,
                       const uint64_t session_id, const gert::GertRuntimeStub &stub)
      : graph_(std::move(graph)),
        graph_id_(graph_id),
        session_id_(session_id),
        stub_(stub) {
    if (BuildOpIndexToTaskInfoMap() != ge::SUCCESS) {
      throw std::invalid_argument("build op index to task type map failed");
    }

    if (BuildOpNameToArgsAddrMap() != ge::SUCCESS) {
      throw std::invalid_argument("build op name to args addr map failed");
    }
  }

  /**
   * 保存fm段实际地址和长度
   * @param addr
   * @param length
   * @return
   */
  ge::Status SetFmAddr(const uint64_t addr, const uint64_t length) {
    AddrSegment addr_segment = {addr, length, 0};
    addr_segments_.emplace_back(addr_segment);
    GELOGD("set addr segment fm addr:%lu, length:%lu", addr, length);
    return ge::SUCCESS;
  }

  /**
   * 保存model复用的input的的地址和长度
   * @param input_index
   * @param inputs
   * @return
   */
  ge::Status SetModelInputAddr(const std::vector<int64_t> &input_index, const std::vector<ge::Tensor> &inputs) {
    for (const int64_t &index : input_index) {
      if (index >= (int64_t)inputs.size()) {
        GELOGE(ge::FAILED, "index:%lu exceed inputs size:%z", index, inputs.size());
        return ge::FAILED;
      }

      uint64_t addr = ge::PtrToValue(inputs[index].GetData());
      uint64_t length = inputs[index].GetSize();

      uint32_t data_op_index = 0U;
      for (const auto &node : graph_->GetAllNodes()) {
        const auto &op_desc = node->GetOpDesc();
        GE_CHECK_NOTNULL(op_desc);
        if (ge::OpTypeUtils::IsDataNode(op_desc->GetType())) {
          if (data_op_index == index) {
            const std::vector<int64_t> &output_offset = op_desc->GetOutputOffset();
            AddrSegment addr_segment = {addr, length, output_offset[0]};

            GELOGD("set addr segment data op name:%s, addr:%lu, length:%lu, offset:%ld",
              op_desc->GetName().c_str(), addr, length, output_offset[0]);

            addr_segments_.emplace_back(addr_segment);
            break;
          }
          data_op_index++;
        }
      }
    }
    return ge::SUCCESS;
  }

  /**
   * 保存model复用的output的的地址和长度
   * @param output_index
   * @param outputs
   * @return
   */
  ge::Status SetModelOutputAddr(const std::vector<int64_t> &output_index, const std::vector<ge::Tensor> &outputs) {
    for (const auto &node : graph_->GetAllNodes()) {
      const auto op_desc = node->GetOpDesc();
      GE_CHECK_NOTNULL(op_desc);
      if (op_desc->GetType() == ge::NETOUTPUT) {
        const std::vector<int64_t> &output_offset = op_desc->GetInputOffset();
        for (const int64_t &index : output_index) {
          if (index >= (int64_t)outputs.size()) {
             GELOGE(ge::FAILED, "index:%lu exceed outputs size:%z", index, outputs.size());
            return ge::FAILED;
          }

          uint64_t addr = ge::PtrToValue(outputs[index].GetData());
          uint64_t length = outputs[index].GetSize();

          for (size_t i = 0; i < output_offset.size(); i++) {
            if (index == (int64_t)i) {
              AddrSegment addr_segment = {addr, length, output_offset[i]};
              GELOGD("set addr segment netoutput op name:%s, addr:%lu, length:%lu, offset:%ld",
                op_desc->GetName().c_str(), addr, length, output_offset[i]);

              addr_segments_.emplace_back(addr_segment);
              break;
            }
          }
        }
        break;
      }
    }
    return ge::SUCCESS;
  }

  /**
   * 清除所有地址段信息
   * @param
   * @return
   */
  void ClearAddrSegments() {
    addr_segments_.clear();
  }

  /**
   * 校验地址是否正确
   * @param
   * @return
   */
  ge::Status TaskIoAddressesAreCorrect() {
    if (AnchorAddressesWithSameSymbolAreConsistent() != ge::SUCCESS) {
      return ge::FAILED;
    }

    for (const auto &node : graph_->GetAllNodes()) {
      const auto &op_desc = node->GetOpDesc();
      GELOGD("op name:%s op type:%s libname:%s start to check.",
        op_desc->GetName().c_str(), op_desc->GetType().c_str(), op_desc->GetOpKernelLibName().c_str());

      if (op_desc->GetType() == ge::VARIABLE) {
        GELOGD("op name :%s is variable.", op_desc->GetName().c_str());
        continue;
      }

      if (op_index_to_task_info_.count(op_desc->GetId()) == 0 || op_name_to_args_addr_.count(op_desc->GetName()) == 0) {
        GELOGD("op name :%s no mathing task.", op_desc->GetName().c_str());
        continue;
      }

      uint64_t args_addr = op_name_to_args_addr_[op_desc->GetName()];
      GELOGD("op name:%s, args_addr:%lu.", op_desc->GetName().c_str(), args_addr);

      // 校验输入地址的offset
      if (CheckIoOffset(op_desc, args_addr, ge::kIn) != ge::SUCCESS) {
        return ge::FAILED;
      }

      if (CheckIoOffset(op_desc, args_addr, ge::kOut) != ge::SUCCESS) {
        return ge::FAILED;
      }

      GELOGD("op name:%s check end.", op_desc->GetName().c_str());
    }

    return ge::SUCCESS;
  }

  /**
   * 校验指定节点发生了地址更新
   * @param node_names
   * @return
   */
  ge::Status CheckNodesArgsUpdated(const std::vector<std::string> &node_names) {
    const ge::GeFakeRtMemcpyArgs *rt_memcpy_args = nullptr;
    if (GetFakeRtMemcpyArgs(rt_memcpy_args) != ge::SUCCESS) {
      return ge::FAILED;
    }

    for (auto &node_name : node_names) {
      const auto node = graph_->FindNode(node_name);
      if (node == nullptr ||  node->GetOpDesc() == nullptr) {
        GELOGE(ge::FAILED, "cannot find node name:%s", node_name.c_str());
        return ge::FAILED;
      }

      const auto op_desc = node->GetOpDesc();
      uint64_t args_addr = op_name_to_args_addr_[op_desc->GetName()];
      uint64_t dst_address = ge::PtrToValue(rt_memcpy_args->dst_address);
      if ((args_addr < dst_address) || (args_addr >= dst_address + rt_memcpy_args->copy_len)) {
        GELOGE(ge::FAILED, "node name:%s, args addr:%lu mismatching copy dst addr:%lu, len:%u",
          node_name.c_str(), args_addr, dst_address,  rt_memcpy_args->copy_len);
        return ge::FAILED;
      }

      GELOGD("node name:%s, args addr:%lu matching copy dst addr:%lu, len:%u",
        node_name.c_str(), args_addr, dst_address,  rt_memcpy_args->copy_len);
    }

    return ge::SUCCESS;
  }

  /**
   * 校验指定节点未发生地址更新
   * @param node_names
   * @return
   */
  ge::Status CheckNodesArgsNotUpdated(const std::vector<std::string> &node_names) {
    const ge::GeFakeRtMemcpyArgs *rt_memcpy_args = nullptr;
    if (GetFakeRtMemcpyArgs(rt_memcpy_args) != ge::SUCCESS) {
      return ge::SUCCESS;
    }

    for (auto &node_name : node_names) {
      const auto node = graph_->FindNode(node_name);
      if (node == nullptr ||  node->GetOpDesc() == nullptr) {
        return ge::FAILED;
      }

      const auto op_desc = node->GetOpDesc();
      uint64_t args_addr = op_name_to_args_addr_[op_desc->GetName()];
      uint64_t dst_address = ge::PtrToValue(rt_memcpy_args->dst_address);
      if ((args_addr >= dst_address) && (args_addr < dst_address + rt_memcpy_args->copy_len)) {
        GELOGE(ge::FAILED, "node name:%s, args addr:%lu matching copy dst addr:%lu, len:%u",
          node_name.c_str(), args_addr, dst_address, rt_memcpy_args->copy_len);
        return ge::FAILED;
      }

      GELOGD("node name:%s, args addr:%lu mismatching copy dst addr:%lu, len:%u",
        node_name.c_str(), args_addr, dst_address,  rt_memcpy_args->copy_len);
    }

    return ge::SUCCESS;
  }

private:
  /**
   * 解析taskdef 获取taskinfo
   * @param task_def
   * @return
   */
  // todo 待支持其它task类型的opindex解析
  ge::Status ParseTaskDef(const domi::TaskDef &task_def) {
    const auto task_type = static_cast<rtModelTaskType_t>(task_def.type());
    int64_t op_index = -1;
    switch (task_type) {
      case RT_MODEL_TASK_KERNEL: {
        const domi::KernelDef &kernel_def = task_def.kernel();
        domi::KernelContext context = kernel_def.context();
        op_index = static_cast<int64_t>(context.op_index());
        op_index_to_task_info_[op_index].task_type = task_type;
        op_index_to_task_info_[op_index].kernel_type = static_cast<ge::ccKernelType>(context.kernel_type());
        break;
      }
      case RT_MODEL_TASK_ALL_KERNEL: {
        const domi::KernelDefWithHandle &kernel_def = task_def.kernel_with_handle();
        domi::KernelContext context = kernel_def.context();
        op_index = static_cast<int64_t>(context.op_index());
        op_index_to_task_info_[op_index].task_type = task_type;
        op_index_to_task_info_[op_index].kernel_type = static_cast<ge::ccKernelType>(context.kernel_type());
        break;
      }
      case RT_MODEL_TASK_DSA_TASK: {
        const domi::DSATaskDef &dsa_task = task_def.dsa_task();
        op_index = dsa_task.op_index();
        op_index_to_task_info_[op_index].task_type = task_type;
        op_index_to_task_info_[op_index].kernel_type = ge::ccKernelType::INVALID; // dsa 不使用该字段
        break;
      }
      case RT_MODEL_TASK_MEMCPY_ASYNC: {
        const domi::MemcpyAsyncDef &memcpy_async = task_def.memcpy_async();
        op_index = memcpy_async.op_index();
        op_index_to_task_info_[op_index].task_type = task_type;
        op_index_to_task_info_[op_index].kernel_type = ge::ccKernelType::INVALID; // memcpyasync 不使用该字段
        break;
      }
      case RT_MODEL_TASK_STREAM_SWITCH: {
        const domi::StreamSwitchDef &stream_switch = task_def.stream_switch();
        op_index = stream_switch.op_index();
        op_index_to_task_info_[op_index].task_type = task_type;
        op_index_to_task_info_[op_index].kernel_type = ge::ccKernelType::INVALID;
        break;
      }
      default:
        // 图编译过程中会新增op，会存在不支持的op
        GELOGD("not support task type:%d.", task_type);
        break;
    }

    if(op_index >= 0) {
      GELOGD("op index:%ld, task type:%d, kernel type:%d.", op_index, op_index_to_task_info_[op_index].task_type,
        op_index_to_task_info_[op_index].kernel_type);
    }

    return ge::SUCCESS;
  }

  /**
   * 根据task类型获取io addr
   * @param args_addr
   * @param op_desc
   * @param task_info
   * @param io_type
   * @param io_index
   * @param io_addr
   * @return
   */
  // todo 待支持其它task类型的offset解析
  ge::Status GetArgsIoAddr(const uint64_t args_addr, const ge::OpDescPtr op_desc, const TaskInfo &task_info,
                           const ge::IOType io_type, const int32_t io_index,  uint64_t &io_addr) {
    int32_t offset;
    switch(task_info.task_type) {
      case RT_MODEL_TASK_KERNEL: {
        if (io_type == ge::kIn) {
          offset = io_index * sizeof(uint64_t*);
        } else {
          offset = (ge::ModelUtils::GetInputSize(op_desc).size() + io_index) * sizeof(uint64_t*);
        }

        if (task_info.kernel_type == ge::ccKernelType::AI_CPU) {
          offset = offset + sizeof(aicpu::AicpuParamHead);
        }
        io_addr = *(uint64_t*)((uint8_t*)args_addr + offset);
        break;
      }
      case RT_MODEL_TASK_DSA_TASK : {
        uint32_t addr_low = 0;
        uint64_t addr_high = 0;
        if (io_type == ge::kIn) {
          if (io_index == 0) { // cout
            addr_low = *((uint32_t*)args_addr + 8);
            addr_high = *((uint32_t*)args_addr + 9);
          } else if (io_index == 1) { // seed
            addr_low = *((uint32_t*)args_addr + 6);
            addr_high = *((uint32_t*)args_addr + 7);
          } else { // todo: input 3 和 input 4 当前未解析
            io_addr = 0;
            break;
          }
        } else {
            addr_low = *(uint32_t*)args_addr;
            addr_high = *((uint32_t*)args_addr + 1);
        }

        io_addr = addr_low | (addr_high << 32);;
        break;
      }
      case RT_MODEL_TASK_MEMCPY_ASYNC: {
        if (io_type == ge::kIn) {
          io_addr = *(uint64_t*)args_addr;
        } else {
          io_addr = *(uint64_t*)((uint64_t*)args_addr + 1);
        }
        break;
      }
      case RT_MODEL_TASK_STREAM_SWITCH: {
        io_addr = *((uint64_t *)((uint64_t *)(args_addr) + io_index));;
        break;
      }
      default:
        throw std::invalid_argument("not support task type");
        break;
    }

    GELOGD("op name:%s, task type:%d, ,kernel_type:%d, io type:%d, io index:%d, io args addr:%lu.",
      op_desc->GetName().c_str(), task_info.task_type, task_info.kernel_type, io_index, io_type, io_addr);
    return ge::SUCCESS;
  }

  /**
   * 构建opindex和task info的映射
   * @param
   * @return
   */
  ge::Status BuildOpIndexToTaskInfoMap() {
    ge::SessionManager *session_manager = GetSessionManager();
    GE_CHECK_NOTNULL(session_manager);

    ge::SessionPtr session = session_manager->GetSession(session_id_);
    GE_CHECK_NOTNULL(session);

    const ge::GraphManager &graph_manager = session->getGraphManagerObj(); // 当前无函数可以获取graph manager
    ge::GraphNodePtr graph_node;
    ge::Status ret = graph_manager.GetGraphNode(graph_id_, graph_node);
    if (ret != ge::SUCCESS) {
      GELOGE(ge::FAILED, "get graph node failed, graph id:%u", graph_id_);
      return ge::FAILED;
    }
    ge::FlowModelPtr flow_model = graph_node->GetFlowModel();
    const auto ge_root_model = std::dynamic_pointer_cast<ge::GeRootModel>(flow_model->GetSubmodels().begin()->second);
    GE_CHECK_NOTNULL(ge_root_model);

    const auto &root_graph = ge_root_model->GetRootGraph();
    GE_CHECK_NOTNULL(root_graph);

    const auto &name_to_model = ge_root_model->GetSubgraphInstanceNameToModel();
    const auto it = name_to_model.find(root_graph->GetName());
    const ge::GeModelPtr ge_model = (it != name_to_model.end()) ? it->second : nullptr;
    GE_CHECK_NOTNULL(ge_model);

    const auto &model_task_def = ge_model->GetModelTaskDefPtr();
    const size_t task_size = static_cast<size_t>(model_task_def->task_size());
    for (size_t i = 0; i < task_size; ++i) {
      domi::TaskDef *const task_def = model_task_def->mutable_task(static_cast<int32_t>(i));
      (void)ParseTaskDef(*task_def);
    }

    return ge::SUCCESS;
  }

  ge::Status rtSwitchArgsTraversal(uint64_t &op_args_addr_min_, uint64_t &op_args_addr_max_) {
    for (const auto &switch_arg : stub_.GetRtsRuntimeStub().GetAllSwitchArgs()) {
      auto node_name = switch_arg.GetTag();
      uint64_t addresses = 0;
      if (node_name == nullptr) {
        GELOGD("switch without a tag.");
        continue;
      }

      addresses = switch_arg.switch_addr_;
      if (addresses == 0) {
          GELOGE(ge::FAILED, "switch node:%s addr is 0.", (*node_name).c_str(), addresses);
          return ge::FAILED;
      }

      const auto node = graph_->FindNode(*node_name);
      if (node == nullptr ||  node->GetOpDesc() == nullptr) {
        GELOGE(ge::FAILED, "switch node:%s cannot find address.", (*node_name).c_str());
        return ge::FAILED;
      }

      string node_name_str = *node_name;
      op_name_to_args_addr_[node_name_str] = addresses;
    }

    GELOGD("op args addr min:%lu, addr max:%lu.", op_args_addr_min_, op_args_addr_max_);
    return ge::SUCCESS;
  }

  ge::Status rtLaunchArgsTraversal(uint64_t &op_args_addr_min_, uint64_t &op_args_addr_max_) { 
    for (const auto &launch_arg : stub_.GetRtsRuntimeStub().GetAllLaunchArgs()) {
      auto node_name = launch_arg.GetTag();
      uint64_t addresses = 0;
      if (node_name == nullptr) {
        GELOGD("launch without a tag.");
        continue;
      }

      if (launch_arg.GetType() == RT_GNL_CTRL_TYPE_STARS_TSK_FLAG) {  // rtGeneralCtrl
        // dsa 算子，address 从rtLaunchSqeUpdateTask中拿到
        for (const auto & sqe_update_task_args : stub_.GetRtsRuntimeStub().GetLaunchSqeUpdateTaskArgs()) {
          if (launch_arg.GetStreamId() == sqe_update_task_args.stream_id &&
            launch_arg.GetTaskId() == sqe_update_task_args.task_id) {
            addresses = ge::PtrToValue(const_cast<void *>(sqe_update_task_args.src));
          }
        }
      } else if (launch_arg.GetType() == RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG) { // rtGeneralCtrl
        addresses = launch_arg.cpy_addr_;
      } else if (launch_arg.GetArgsExRaw() != nullptr) {
        addresses = ge::PtrToValue(launch_arg.GetArgsExRaw()->args);
      }

      if (addresses == 0) {
          GELOGE(ge::FAILED, "launch node:%s addr is 0.", (*node_name).c_str(), addresses);
          return ge::FAILED;
      }

      const auto node = graph_->FindNode(*node_name);
      if (node == nullptr ||  node->GetOpDesc() == nullptr) {
        GELOGE(ge::FAILED, "launch node:%s cannot find address.", (*node_name).c_str());
        return ge::FAILED;
      }

      GELOGD("launch node:%s addr:%lu, stream id:%u, task id:%u.",
        (*node_name).c_str(), addresses, launch_arg.GetStreamId(), launch_arg.GetTaskId());

      string node_name_str = *node_name;
      op_name_to_args_addr_[node_name_str] = addresses;

      // todo：MemcpyAsync为条件算子或者dsa插入的op, st使用ts内存, 不在hbm里
      if (node_name_str.find("MemcpyAsync") == string::npos) {
        op_args_addr_min_ =
          op_args_addr_min_ == 0 ? addresses : (addresses < op_args_addr_min_ ? addresses : op_args_addr_min_);
        op_args_addr_max_ =
          op_args_addr_max_ == 0 ? addresses : (addresses > op_args_addr_max_ ? addresses : op_args_addr_max_);
      }
    }
    GELOGD("op args addr min:%lu, addr max:%lu.", op_args_addr_min_, op_args_addr_max_);
    return ge::SUCCESS;
  }

  /**
   * 构建opname和args addr的映射
   * @param
   * @return
   */
  ge::Status BuildOpNameToArgsAddrMap() {
    op_args_addr_min_ = 0;
    op_args_addr_max_ = 0;
    
    auto ret = rtSwitchArgsTraversal(op_args_addr_min_, op_args_addr_max_);
    if (ret != ge::SUCCESS) {
      return ret;
    }
  
    ret = rtLaunchArgsTraversal(op_args_addr_min_, op_args_addr_max_);

    return ret;
  }


  /**
   * 校验同一symbol下所有anchor的地址是否一致
   * @param
   * @return
   */
  // todo swtich的const 输出和其添加的rtmempcpy的地址不一致
  ge::Status AnchorAddressesWithSameSymbolAreConsistent() {
    ge::SymbolToAnchors symbol_to_anchors;
    ge::AnchorToSymbol anchor_to_symbol;

    if (ge::GraphUtils::GetRefMapping(graph_, symbol_to_anchors, anchor_to_symbol) != ge::SUCCESS) {
      return ge::FAILED;
    }

    for (const auto &[symbol, anchors] : symbol_to_anchors) {
      uint64_t addr_reference = 0;
      for (const auto &node_index_io : anchors) {
        string node_name  = node_index_io.node_ptr_->GetName();
        string op_desc_name = node_index_io.node_ptr_->GetOpDesc()->GetName();
        int64_t op_index = node_index_io.node_ptr_->GetOpDesc()->GetId();
        ge::IOType io_type = node_index_io.io_type_;
        uint32_t io_index =  node_index_io.index_;
        uint64_t addr = 0;

        GELOGD("symbol:%s, node name:%s, op index:%ld, opdesc name:%s, io index:%u, io type:%d",
          symbol.c_str(), node_name.c_str(), op_index, op_desc_name.c_str(), io_index, io_type);

        // data op的input offset以及netoutput的outoffset 为0，过滤掉
        if ((io_type == ge::kIn && node_index_io.node_ptr_->GetOpDesc()->GetInputOffset().size() == 0) ||
          (io_type == ge::kOut && node_index_io.node_ptr_->GetOpDesc()->GetOutputOffset().size() == 0)) {
          GELOGD("symbol:%s, node name:%s, op index:%ld, opdesc name:%s has no offset",
            symbol.c_str(), node_name.c_str(), op_index, op_desc_name.c_str());
          continue;
        }

        // 没有生成task的op过滤掉
        if (op_index_to_task_info_.count(op_index) == 0 || op_name_to_args_addr_.count(op_desc_name) == 0) {
          GELOGD("symbol:%s, op name :%s no mathing task.", symbol.c_str(), op_desc_name.c_str());
          continue;
        }

        uint64_t args_addr = op_name_to_args_addr_[op_desc_name];
        if (GetArgsIoAddr(args_addr, node_index_io.node_ptr_->GetOpDesc(),
          op_index_to_task_info_[op_index], io_type, io_index, addr) !=  ge::SUCCESS) {
          return ge::FAILED;
        }

        // todo st用例中，data op在args table中输出填入的地址为0，过滤掉； dsa 的input2/input3未解析，过滤掉
        if (addr == 0) {
            GELOGD("symbol:%s, node name:%s, op index:%ld, io index:%u, io type:%d, addr:%lu",
              symbol.c_str(), node_name.c_str(), op_index, io_index, io_type, addr);
            continue;
        }

        if (addr_reference == 0) {
          addr_reference = addr;
        }

        if (addr_reference != addr) {
          GELOGE(ge::FAILED, "symbol:%s, node name:%s, op index:%ld, " \
            "io index:%u, io type:%d, addr_reference:%lu, addr:%lu, addr check failed.",
            symbol.c_str(), node_name.c_str(), op_index, io_index, io_type, addr_reference, addr);
          return ge::FAILED;
        }

        GELOGD("symbol:%s, node name:%s, op index:%ld, " \
          "io index:%u, io type:%d, addr_reference:%lu, addr:%lu, addr check success",
          symbol.c_str(), node_name.c_str(), op_index, io_index, io_type, addr_reference, addr);
      }
    }

    return ge::SUCCESS;
  }


  /**
   * 判断实际IO地址推算的offset和编译态生成的opdesc里的offset是否一致
   * @param op_desc
   * @param args_addr
   * @param io_type
   * @return
   */
  ge::Status CheckIoOffset(const ge::OpDescPtr op_desc, const uint64_t args_addr, const ge::IOType io_type) {
    vector<int64_t> offset = (io_type == ge::kIn ? op_desc->GetInputOffset() : op_desc->GetOutputOffset());
    if (offset.size() == 0) {
      GELOGD("op name:%s input offset size is 0.", op_desc->GetName().c_str());
      return ge::SUCCESS;
    }

    uint64_t addr;
    int32_t addr_segments_match = 0;
    for (size_t i = 0; i < offset.size(); i++) {
      if (GetArgsIoAddr(args_addr, op_desc,
        op_index_to_task_info_[op_desc->GetId()], io_type, i, addr) !=  ge::SUCCESS) {
        return ge::FAILED;
      }

      for (size_t j = 0; j < addr_segments_.size(); j++) {
        if (addr >= addr_segments_[j].addr && addr < addr_segments_[j].addr + addr_segments_[j].length) {
          addr_segments_match = 1;
          // 根据实际地址 - 段实际起始地址 + 段的逻辑偏移，推算逻辑offset
          uint64_t addr_offset = addr -  addr_segments_[j].addr + addr_segments_[j].offset;
          if (addr_offset != (uint64_t)offset[i]) {
            GELOGE(ge::FAILED, "node name:%s, op index:%ld, io index:%u, io type:%d, addr:%lu, offset:%lu, " \
              "is inconsistent with compiled offset:%lu",
              op_desc->GetName().c_str(), op_desc->GetId(), i, io_type, addr, addr_offset, offset[i]);
            return ge::FAILED;
          } else {
            GELOGD("node name:%s, op index:%ld, io index:%u, io type:%d, addr:%lu, offset:%lu, " \
              "is consistent with compiled offset:%lu",
              op_desc->GetName().c_str(), op_desc->GetId(), i, io_type, addr, addr_offset, offset[i]);
          }
        }
      }

      if (addr_segments_match == 0) {
        // dt中data的output addr为0
        // 非fm和io段的地址，比如fix地址，不在addr segments内
        // todo ：增加地址是否在fm和io段内校验的公共接口， 用例里面新增该校验点
        GELOGD("op name:%s io type:%d, addr:%lu is no matching addr segment.",
            op_desc->GetName().c_str(), io_type, addr);
      }
    }

    return ge::SUCCESS;
  }

  /**
   * 获取args table H2D拷贝的fake信息
   * @param op_desc
   * @return
   */
  ge::Status GetFakeRtMemcpyArgs(const ge::GeFakeRtMemcpyArgs *&rt_memcpy_args) {
    for (const auto &args : stub_.GetRtsRuntimeStub().GetRtMemcpyRecords()) {
      uint64_t dst_address = ge::PtrToValue(args.dst_address);
      if (dst_address >= op_args_addr_min_ && dst_address <= op_args_addr_max_) {
        rt_memcpy_args = &args;
        GELOGD("rt memcpy args addr:%lu, len:%u",
          ge::PtrToValue(rt_memcpy_args->dst_address), rt_memcpy_args->copy_len);
        return ge::SUCCESS;
      }
    }

    GELOGD("rt memcpy args cannot find");
    return ge::FAILED;
  }

 private:
  ge::ComputeGraphPtr graph_;
  uint32_t graph_id_;
  uint64_t session_id_;
  const gert::GertRuntimeStub &stub_;
  std::vector<AddrSegment> addr_segments_;
  std::unordered_map<string, uint64_t> op_name_to_args_addr_;
  uint64_t op_args_addr_min_;
  uint64_t op_args_addr_max_;
  std::unordered_map<int64_t, TaskInfo> op_index_to_task_info_;
};

}  // namespace gert
#endif  // AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_INCLUDE_COMMON_ARGS_CHECKER_H_
