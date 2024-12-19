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
#include "ascir_custom_ops.h"
#include "graph/ascend_ir/ascend_ir.h"
#include "graph/ascend_ir/ascendir_dump_utils.h"
#include "base/att_const_values.h"
#include "ascir_ops.h"
using namespace ge::ascir_op;
using namespace att;
namespace ge {
namespace ascir {
namespace cg {
void BuildAscendGraph(ge::AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
  auto ND = ge::expression::Expression::CreateExpression("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data = graph.CreateContiguousData("input", DT_FLOAT, {nd});
  auto mul_tmp_value = TbufData("mul_tmp_value", graph, DT_FLOAT, {nd.id}, {ND}, {ONE}).TBuf(Position::POSITION_VECOUT);
  auto div_tmp_value = TbufData("div_tmp_value", graph, DT_FLOAT, {nd.id}, {ND}, {ONE}).TBuf(Position::POSITION_VECOUT);
  auto exp_tmp_value = TbufData("exp_tmp_value", graph, DT_FLOAT, {nd.id}, {ND}, {ONE}).TBuf(Position::POSITION_VECOUT);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data).TQue(Position::POSITION_VECIN, 1, 1);
      auto [vf_call1_1, vf_call1_2] = VfCall1("vf_call1", load1, mul_tmp_value, div_tmp_value, exp_tmp_value);
      vf_call1_1.Use(mul_tmp_value);
      vf_call1_2.Use(div_tmp_value);
      auto vf_call2 = VfCall2("vf_call2", load1, vf_call1_1, div_tmp_value);
      auto y = Store("y", vf_call2);
      auto output = Output("vf_call_output", y);
    }
  }
}
}
}
}

Status GenerateAscGraphs(std::vector<ge::AscGraph> &graphs) {
  ge::AscGraph graph("graph");
  ge::ascir::cg::BuildAscendGraph(graph);
  graph.SetTilingKey(0);
  graphs.emplace_back(graph);
  return SUCCESS;
}

void GeneratorAttOptions(std::map<std::string, std::string> &options) {
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
}
