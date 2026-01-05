/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "src/es_showcase.h"
#include <iostream>
#include <map>
#include <functional>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "utils.h"

int main(int argc, char **argv) {
  if (argc < 2) {
    // 无参数：默认 dump 图
    es_showcase::MakePfaHcomGraphByEsAndDump();
    return 0;
  }

  std::string arg1 = argv[1];

  // 检查是否是 dump 命令
  if (arg1 == "dump") {
    if (argc >= 3) {
      std::string case_name = argv[2];
      std::cout << "[Info] Dumping case: " << case_name << std::endl;
    }
    es_showcase::MakePfaHcomGraphByEsAndDump();
    return 0;
  }

  ge::AscendString device_id = argv[1];
  ge::AscendString rank_table_file = std::getenv("RANK_TABLE_FILE");

  // 从环境变量读取 rank_id（逻辑 rank，从 0 开始）
  const char* rank_id_env = std::getenv("RANK_ID");
  if (rank_id_env == nullptr) {
    std::cerr << "[Error] RANK_ID environment variable not set\n";
    return -1;
  }
  ge::AscendString rank_id = rank_id_env;

  std::map<ge::AscendString, ge::AscendString> config = {
    {"ge.exec.deviceId", device_id},
    {"ge.graphRunMode", "1"},
    {"ge.exec.rankTableFile", rank_table_file},
    {"ge.exec.rankId", rank_id}  // 使用正确的 rank_id
  };
  auto ret = ge::GEInitialize(config);
  if (ret != ge::SUCCESS) {
    std::cerr << "GE initialize failed\n";
    return -1;
  }
  int result = -1;
  if (es_showcase::MakePfaHcomGraphByEsAndRun() == 0) {
    result = 0;
  }
  ge::GEFinalize();
  return result;
}
