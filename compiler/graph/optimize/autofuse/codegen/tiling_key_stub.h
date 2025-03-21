/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __AUTOFUSE_TILING_KEY_STUB_H__
#define __AUTOFUSE_TILING_KEY_STUB_H__

#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace stub {
class TilingKeyStub {
 public:
  static TilingKeyStub &Instance() {
    static TilingKeyStub instance;
    return instance;
  }
  TilingKeyStub(const TilingKeyStub &) = delete;
  TilingKeyStub &operator=(const TilingKeyStub &) = delete;

  uint32_t GetTilingIndex(const std::string &graph_name) const;

 private:
  TilingKeyStub() {
    ParseConfig();
  }
  void ParseConfig();
  std::map<std::string, uint32_t> hint_graph_to_index_;
};

}  // namespace stub

#endif