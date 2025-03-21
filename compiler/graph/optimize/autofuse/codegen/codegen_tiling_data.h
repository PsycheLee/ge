/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __CODEGEN_TILING_DATA_H__
#define __CODEGEN_TILING_DATA_H__

#include <string>

#include "ascir.h"
#include "schedule_result.h"
namespace codegen {

class TilingData {
 public:
  explicit TilingData(const std::string &kernel_name, const std::string &class_name = "TilingData");
  std::string Generate(const std::vector<ascir::ScheduleResult> &schedule_results);

 protected:
  std::string class_name;
  std::string kernel_name;

  static std::string kMacrosAndIncludes;
  static std::string kCommonTilingFiled;

  std::string ClassBegin(const std::string& kernel_name, const std::string& class_name);
  std::string DataFieldDefine(ascir::SizeVar &size);
  std::string StructDataFiledDefine(const std::string& type_name, const std::string& filed_name);
  std::string ClassEnd();
  std::string ClassRegister();
  void ProcessSingleGroup(const ascir::ScheduleGroup &schedule_group, std::stringstream &ss);
  void ProcessMultiGroup(uint64_t pos, const std::vector<ascir::ScheduleGroup> &schedule_groups, std::stringstream &ss1,
                         std::stringstream &ss2);
};
};  // namespace codegen

#endif
