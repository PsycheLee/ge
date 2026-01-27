/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_LOAD_AND_RUN_SOURCE_FILE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_LOAD_AND_RUN_SOURCE_FILE_GENERATOR_H_

#include "file_generator.h"


namespace ge {
class LoadAndRunSourceFileGenerator : public FileGenerator {
 protected:
  void AddLine(const std::string &content) override;
  void GenHeader() override;
  Status GenBody() override;
  Status GenTaskCode() override;
 private:
  void GenConsts();
  void GenCommonFuncs();
  void GenLoadImpl();
  Status GenRunImpl();
  void GenCTypeApiImpl();
};
}

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_LOAD_AND_RUN_SOURCE_FILE_GENERATOR_H_