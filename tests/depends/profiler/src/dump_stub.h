/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef DUMP_STUB_H_
#define DUMP_STUB_H_
#include <vector>
#include <memory>
#include <mutex>
namespace ge {
class DumpStub {
 public:
  static DumpStub &GetInstance();
  void *Get(uint32_t space, uint32_t &atomic_index) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint64_t> unit(100, 0UL);
    for (uint32_t i = 0; i < space; ++i) {
      units_.emplace_back(unit);
    }
    atomic_index = units_.size();
    return units_[units_.size()-1].data();
  }

  void* GetByIndex(const uint64_t atomic_index) {
    return units_[atomic_index].data();
  }

  void Clear() {
    units_.clear();
  }

  std::vector<std::vector<uint64_t>> &GetUnits() {
    std::lock_guard<std::mutex> lk(mu_);
    return units_;
  }
 private:
  DumpStub() = default;
  std::mutex mu_;
  std::vector<std::vector<uint64_t>> units_;
};
}



#endif  // DUMP_STUB_H_
