/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "custom_ascend_graph.h"
#include "graph/ascend_ir.h"
#include "ascir_ops.h"
using namespace ge::ascir_op;
void BuildOriginGraph(ge::AscGraph &graph) {
  (void)graph;
}
void AddScheInfoToGraph(ge::AscGraph &graph) {
  (void)graph;
}
void AddBuffInfoToGraph(ge::AscGraph &graph) {
  (void)graph;
}

Status GenerateAscGraphs(std::vector<ge::AscGraph> &graphs) {
  (void)graphs;
  return SUCCESS;
}

void GeneratorAttOptions(std::map<std::string, std::string> &options) {
  (void)options;
}