/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "common/debug/memory_dumper.h"
#include "common/dump/exception_dumper.h"
#include "macro_utils/dt_public_unscope.h"

namespace ge {
class UtestMemoryDumper : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(UtestMemoryDumper, OpenFile_success) {
MemoryDumper memory_dumper;
const std::string dump_file_path = "./test_file";
EXPECT_NE(MemoryDumper::OpenFile(dump_file_path), -1);
}

TEST_F(UtestMemoryDumper, OpenLongFile_success) {
  MemoryDumper memory_dumper;
  std::string dump_file_path = "./test_file_";
  std::string back_end(560, 'a');
  dump_file_path += back_end;
  EXPECT_NE(MemoryDumper::OpenFile(dump_file_path), -1);
}

}
