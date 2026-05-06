/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>

#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"
#include "where_like_custom.h"

using ge::Operator;

namespace ge {
bool GenGraph(Graph &graph) {
  const std::vector<int64_t> input_shape = {8};
  TensorDesc input_desc(Shape(input_shape), FORMAT_ND, DT_BOOL);
  TensorDesc output_desc(Shape({8, 1}), FORMAT_ND, DT_INT64);

  auto data = op::Data("data");
  data.update_input_desc_x(input_desc);
  data.update_output_desc_y(input_desc);

  auto where = op::WhereLikeCustom("where_like").set_input_x(data);
  where.update_output_desc_y(output_desc);

  std::vector<Operator> inputs{data};
  std::vector<Operator> outputs{where};

  graph.SetInputs(inputs).SetOutputs(outputs);
  return graph.SaveToFile("./single_where_like.air");
}
}  // namespace ge

int main(int argc, char *argv[]) {
  (void)argc;
  (void)argv;
  std::cout << "========== Test Start ==========" << std::endl;
  ge::Graph graph("ThirdClassWhereGraph");
  const bool ret = ge::GenGraph(graph);
  if (ret == ge::GRAPH_SUCCESS) {
    std::cout << "========== Generate Graph Success! ==========" << std::endl;
    return 0;
  }
  std::cout << "========== Generate Graph Failed! ==========" << std::endl;
  return -1;
}
