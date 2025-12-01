/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef SAMPLES_ES_SHOWCASE_MAKE_SIMPLE_H_
#define SAMPLES_ES_SHOWCASE_MAKE_SIMPLE_H_
#include <memory>
#include "graph/graph.h"
namespace es_showcase {
  std::unique_ptr<ge::Graph> MakeSubGraphByEs();
  void MakeSubGraphByEsAndDump();
  std::unique_ptr<ge::Graph> MakeSubSoftMaxGraphByEs();
  void MakeSubSoftMaxGraphByEsAndDump();
  int MakeAddSubMulDivGraphByEsAndRun();

  std::unique_ptr<ge::Graph> MakeTransformerGraphByEs();
  void MakeTransformerGraphByEsAndDump();
  int MakeTransformerGraphByEsAndRun();
}
#endif //SAMPLES_ES_SHOWCASE_MAKE_SIMPLE_H_