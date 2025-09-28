/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "jit_execution/user_graph_ctrl.h"
#include "hybrid/model/hybrid_model_builder.h"
#include <stdio.h>
#include <gtest/gtest.h>
#include "mmpa/mmpa_api.h"
#include "macro_utils/dt_public_scope.h"
#include "framework/common/helper/model_helper.h"
#include "hybrid/node_executor/aicore/aicore_op_task.h"
#include "graph/utils/graph_utils_ex.h"
#include "stub/gert_runtime_stub.h"
#include "common/share_graph.h"
#include "proto/task.pb.h"
#include "faker/ge_model_builder.h"

namespace ge {
std::string GetAutofuseSoPath() {
  std::string cmake_binary_path = CMAKE_BINARY_DIR;
  return cmake_binary_path + "/tests/depends/op_stub/libautofuse_stub.so";
}

ge::ComputeGraphPtr BuildAutofuseGraph() {
    auto graph = gert::ShareGraph::AutoFuseNodeGraph();
    (void)ge::AttrUtils::SetInt(graph, "_all_symbol_num", 8);
    auto fused_graph_node = graph->FindNode("fused_graph");
    auto fused_graph_node1 = graph->FindNode("fused_graph1");

    auto autofuse_stub_so = GetAutofuseSoPath();
    std::cout << "bin path: " << autofuse_stub_so << std::endl;
    (void)ge::AttrUtils::SetStr(fused_graph_node->GetOpDesc(), "bin_file_path", autofuse_stub_so);
    (void)ge::AttrUtils::SetStr(fused_graph_node1->GetOpDesc(), "bin_file_path", autofuse_stub_so);

    return graph;
}

class AutofuseOfflineSt : public testing::Test {};
TEST_F(AutofuseOfflineSt, CheckSaveAndLoadAutofuseSo) {
  std::string output_file{"split_opp.om"};
  auto graph = BuildAutofuseGraph();
  auto ge_root_model = gert::GeModelBuilder(graph).BuildGeRootModel();

  ModelHelper model_helper;
  ModelBufferData model_buff;
  Status ret = model_helper.SaveToOmRootModel(ge_root_model, output_file, model_buff, true);
  EXPECT_EQ(ret, SUCCESS);

  OmFileLoadHelper load_helper;
  load_helper.is_inited_ = true;
  OmFileContext cur_ctx;
  ModelPartition so_patition;
  so_patition.type = ModelPartitionType::SO_BINS;
  auto so_data = std::unique_ptr<char[]>(new(std::nothrow) char[20]);
  so_patition.data = reinterpret_cast<uint8_t*>(so_data.get());
  so_patition.size = 20;
  cur_ctx.partition_datas_.push_back(so_patition);
  load_helper.model_contexts_.push_back(cur_ctx);
  EXPECT_EQ(model_helper.LoadOpSoBin(load_helper, ge_root_model), SUCCESS);
}
}