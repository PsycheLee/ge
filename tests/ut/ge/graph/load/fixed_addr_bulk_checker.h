/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TESTS_UT_GE_GRAPH_LOAD_FIXED_ADDR_BULK_CHECKER_H_
#define AIR_CXX_TESTS_UT_GE_GRAPH_LOAD_FIXED_ADDR_BULK_CHECKER_H_
#include <set>
#include "stub/gert_runtime_stub.h"
#include "executor/graph/load/model_manager/task_args_refresh_type_classifier.h"
#include "task_args_refresh_type_classifier_common_header.h"
namespace ge {
class FixedAddrBulkChecker {
 public:
  FixedAddrBulkChecker(const gert::GertRuntimeStub &runtime_stub, const ModelArgsManager::FixedAddrBulk &fab,
                       const std::unordered_map<std::string, std::vector<size_t>> &node_names_to_task_indexes)
      : runtime_stub_(runtime_stub), fab_(fab), node_names_to_task_indexes_(node_names_to_task_indexes) {}

  bool Check(std::string &ret) const {
    std::stringstream ss;
    auto mem_info = CheckExists(ss);
    if (mem_info == nullptr) {
      ret = ss.str();
      return false;
    }
    auto result = CheckAllPiecesAddrInBaseRange(mem_info, ss);
    result &= CheckAllPiecesConnectionCorrect(ss);
    ret = ss.str();
    return result;
  }

  struct FixedMemoryInput {
    const char *node_name;
    TaskArgsRefreshTypeClassifier::IndexType iow_type;
    size_t index;
  };

  FixedAddrBulkChecker &FixedMemory(std::vector<FixedMemoryInput> same_addrs) {
    std::set<TaskArgsRefreshTypeClassifier::TaskFixedAddr> fixed_memories;
    for (const auto &fixed_mem : same_addrs) {
      fixed_memories.insert(TaskArgsRefreshTypeClassifier::TaskFixedAddr{
          node_names_to_task_indexes_.at(fixed_mem.node_name).at(0), fixed_mem.index, fixed_mem.iow_type});
    }
    same_addr_fixed_mems_.emplace_back(std::move(fixed_memories));
    return *this;
  }

 private:
  const gert::RuntimeStubImpl::MemoryInfo *CheckExists(std::stringstream &ss) const {
    if (fab_.device_addr.Get() == 0UL) {
      ss << "Fixed addr bulk does not exists";
      return nullptr;
    }
    auto &addrs_to_mem_info = runtime_stub_.GetRtsRuntimeStub().GetAllocatedRtsMemory();
    auto base_addr = fab_.device_addr.Get();
    auto iter = addrs_to_mem_info.find((void *)base_addr);
    if (iter == addrs_to_mem_info.end()) {
      ss << "Fixed memory addr " << std::hex << base_addr << "does not exists from rts";
      return nullptr;
    }
    if (iter->second.rts_mem_type != RT_MEMORY_TS) {
      ss << "Invalid rts memory type " << std::hex << iter->second.rts_mem_type << ", expect RT_MEMORY_TS";
      return nullptr;
    }
    return &iter->second;
  }
  bool CheckAllPiecesAddrInBaseRange(const gert::RuntimeStubImpl::MemoryInfo *mem_info, std::stringstream &ss) const {
    auto base_addr = fab_.device_addr.Get();
    auto len = mem_info->size;

    for (const auto &piece : fab_.pieces) {
      if (piece.device_addr < base_addr) {
        ss << "Invalid device addr " << std::hex << piece.device_addr << ", task index " << piece.desc.task_index
           << TaskArgsRefreshTypeClassifier::GetIndexTypeStr(piece.desc.iow_index_type) << " " << piece.desc.iow_index
           << ", less than base addr " << std::hex << base_addr;
        return false;
      }
      if (piece.device_addr > base_addr + len) {
        ss << "Invalid device addr " << std::hex << piece.device_addr << ", task index " << piece.desc.task_index
           << TaskArgsRefreshTypeClassifier::GetIndexTypeStr(piece.desc.iow_index_type) << " " << piece.desc.iow_index
           << ", out of range " << std::hex << base_addr << "~" << std::hex << base_addr + len;
        return false;
      }
    }
    return true;
  }
  bool CheckAllPiecesConnectionCorrect(std::stringstream &ss) const {
    std::unordered_map<uint64_t, std::set<TaskArgsRefreshTypeClassifier::TaskFixedAddr>> addrs_to_descs;
    for (const auto &piece : fab_.pieces) {
      addrs_to_descs[piece.device_addr].insert(piece.desc);
    }
    if (same_addr_fixed_mems_.size() != addrs_to_descs.size()) {
      ss << "fixed memory addr count is wrong " << addrs_to_descs.size() << ", expect " << same_addr_fixed_mems_.size();
      return false;
    }
    std::vector<bool> correct(same_addr_fixed_mems_.size(), false);
    for (const auto &addr_and_descs : addrs_to_descs) {
      for (size_t i = 0UL; i < same_addr_fixed_mems_.size(); ++i) {
        if (correct[i]) {
          continue;
        }
        if (same_addr_fixed_mems_[i].count(*(addr_and_descs.second.begin())) > 0) {
          if (same_addr_fixed_mems_[i] != addr_and_descs.second) {
            ss << "Unexpected fixed addrs " << std::endl;
            return false;
          }
          correct[i] = true;
        }
      }
    }

    for (size_t i = 0UL; i < correct.size(); ++i) {
      if (!correct[i]) {
        ss << "fixed addr index " << i << " does not correct " << std::endl;
        return false;
      }
    }
    return true;
  }

 private:
  const gert::GertRuntimeStub &runtime_stub_;
  const ModelArgsManager::FixedAddrBulk &fab_;
  const std::unordered_map<std::string, std::vector<size_t>> &node_names_to_task_indexes_;
  // 每个vector元素代表相同fixed地址的所有piece
  std::vector<std::set<TaskArgsRefreshTypeClassifier::TaskFixedAddr>> same_addr_fixed_mems_;
};
}
#endif  // AIR_CXX_TESTS_UT_GE_GRAPH_LOAD_FIXED_ADDR_BULK_CHECKER_H_
