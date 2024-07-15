/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_3F3DB55345404A7CADAB43BCD64E83D8_H
#define INC_3F3DB55345404A7CADAB43BCD64E83D8_H

#include "task_def_faker.h"
namespace gert {

struct AiCoreTaskDefFaker : public TaskDefFaker {
  AiCoreTaskDefFaker(std::string stub_name = "");
  AiCoreTaskDefFaker(bool with_handle, bool need_atomic, std::string stub_name = "", bool with_aicpu = false);
  AiCoreTaskDefFaker& AtomicStubNum(const std::string &name);
  AiCoreTaskDefFaker& WithHandle();
  AiCoreTaskDefFaker& BinData(uint64_t data);
  AiCoreTaskDefFaker& ArgsFormat(const std::string &args_format);
 private:
  vector<domi::TaskDef> CreateTaskDef(uint64_t op_index = 0) override;
  std::unique_ptr<TaskDefFaker> Clone() const override;

 private:
  void Init();
  bool with_handle_;
  bool need_atomic_;
  bool with_aicpu_;
  bool inited_;
  uint64_t bin_data = 0;
  std::string stub_name_;
  std::string atomic_stub_name_;
  std::string args_format_;
};

}  // namespace gert

#endif
