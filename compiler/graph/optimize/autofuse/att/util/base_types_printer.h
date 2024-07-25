/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
 */

#ifndef ATT_UTILS_BASE_TYPES_PRINTER_H_
#define ATT_UTILS_BASE_TYPES_PRINTER_H_
#include <string>
#include <map>

#include "base/base_types.h"
namespace att {
const std::map<HardwareDef, std::string> g_hardware_name_map = {
  {HardwareDef::GM, "GM"},
  {HardwareDef::L1, "L1"},
  {HardwareDef::L2, "L2"},
  {HardwareDef::L0A, "L0A"},
  {HardwareDef::L0B, "L0B"},
  {HardwareDef::L0C, "L0C"},
  {HardwareDef::UB, "UB"},
  {HardwareDef::BTBUF, "BTBUF"},
  {HardwareDef::CORENUM, "CORENUM"},
  {HardwareDef::HARDWAREERR, "Hardware_unknow"}
};

class BaseTypeUtils {
 public:
  static std::string DumpHardware(const HardwareDef hardware)
  {
    if (g_hardware_name_map.find(hardware) == g_hardware_name_map.end()) {
      return g_hardware_name_map.at(HardwareDef::HARDWAREERR);
    }
    return g_hardware_name_map.at(hardware);
  }
}; 
}  // namespace att
#endif // ATT_UTILS_BASE_TYPES_PRINTER_H_

