/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <condition_variable>
#include <memory>
#include <gtest/gtest.h>
#include "external/ge/ge_api.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/types.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/tensor_utils.h"
#include "graph/load/model_manager/davinci_model.h"

#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/assert/graph_assert.h"
#include "exec_runtime/execution_runtime.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "exec_runtime/runtime_tensor_desc.h"
#include "executor/runtime/local_execution_runtime.h"
#include "compiler/pne/udf/udf_process_node_engine.h"

#include "macro_utils/dt_public_scope.h"
#include "base/pne/manager/process_node_engine_manager.h"
#include "macro_utils/dt_public_unscope.h"

#include "ge_running_env/ge_running_env_faker.h"
#include "ge_running_env/fake_op.h"
#include "pne/npu/npu_process_node_engine.h"
#include "pne/ps/ps_process_node_engine.h"
#include "pne/passes/embedding_service_pass.h"
#include "graph/ge_global_options.h"
#include "depends/runtime/src/runtime_stub.h"
#include "graph/manager/mem_manager.h"

using namespace testing;
using namespace std;
using namespace ge;
rtError_t rtMemQueueDeQueueBuff(int32_t device, uint32_t qid, rtMemQueueBuff_t *outBuf, int32_t timeout) {
  RuntimeTensorDesc mbuf_tensor_desc;
  mbuf_tensor_desc.shape[0] = 4;
  mbuf_tensor_desc.shape[1] = 1;
  mbuf_tensor_desc.shape[2] = 1;
  mbuf_tensor_desc.shape[3] = 224;
  mbuf_tensor_desc.shape[4] = 224;
  mbuf_tensor_desc.dtype = static_cast<int64_t>(DT_INT64);
  mbuf_tensor_desc.data_addr = static_cast<int64_t>(reinterpret_cast<intptr_t>(outBuf->buffInfo->addr));
  if (memcpy_s(outBuf->buffInfo->addr, sizeof(RuntimeTensorDesc), &mbuf_tensor_desc, sizeof(RuntimeTensorDesc)) !=
      EOK) {
    printf("Failed to copy mbuf data, dst size:%zu, src size:%zu\n", outBuf->buffInfo->len, sizeof(RuntimeTensorDesc));
    return -1;
  }
  return 0;
}

rtError_t rtMemQueuePeek(int32_t device, uint32_t qid, size_t *bufLen, int32_t timeout) {
  *bufLen = sizeof(RuntimeTensorDesc) + 224U * 224U;
  return 0;
}
namespace ge {
enum class BatchType {
  kTimeBatch = 0,
  kCountBatch = 1,
};

namespace {
static ComputeGraphPtr BuildBatchComputeGraph(bool is_ok_graph, BatchType batch_type) {
  auto shape = std::vector<int64_t>{1, 2, 3};
  std::string path = "";
  std::string name = "func_name";
  std::vector<std::vector<int64_t>> shapes = {{1, 2, 3}};
  std::vector<DataType> types = {DT_FLOAT};
  std::string engine_type = "UDF";
  DEF_GRAPH(sub_graph_def) {
    auto arg_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, shape);

    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);

    CHAIN(NODE("sub_data", arg_0)->NODE("neg", neg));
  };

  auto sub_graph = ToComputeGraph(sub_graph_def);
  std::vector<std::pair<ge::NodePtr, int32_t>> output_nodes;
  output_nodes.emplace_back(sub_graph->FindNode("neg"), 0);
  sub_graph->SetGraphOutNodesInfo(output_nodes);

  DEF_GRAPH(root_graph_def) {
    auto arg_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, shape);
    if (!is_ok_graph) {
      arg_0.Attr("_time_batch_window", -1);
    }
    if (batch_type == BatchType::kTimeBatch) {
      auto partitioned_call = OP_CFG("PartitionedCall")
                                  .InCnt(1)
                                  .OutCnt(1)
                                  .Attr("_time_batch_window", -1)
                                  .TensorDesc(FORMAT_ND, DT_INT32, shape)
                                  .Build("partitioned_call");
      partitioned_call->RegisterSubgraphIrName("f", SubgraphType::kStatic);
      partitioned_call->AddSubgraphName(sub_graph->GetName());
      partitioned_call->SetSubgraphInstanceName(0, sub_graph->GetName());
      CHAIN(NODE("root_data", arg_0)->NODE(partitioned_call));
    } else if (batch_type == BatchType::kCountBatch) {
      auto partitioned_call = OP_CFG("PartitionedCall")
                                  .InCnt(1)
                                  .OutCnt(1)
                                  .Attr("_count_batch_batch_size", 5)
                                  .TensorDesc(FORMAT_ND, DT_INT32, shape)
                                  .Build("partitioned_call");
      partitioned_call->RegisterSubgraphIrName("f", SubgraphType::kStatic);
      partitioned_call->AddSubgraphName(sub_graph->GetName());
      partitioned_call->SetSubgraphInstanceName(0, sub_graph->GetName());
      CHAIN(NODE("root_data", arg_0)->NODE(partitioned_call));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  sub_graph->SetParentNode(root_graph->FindNode("partitioned_call"));
  sub_graph->SetParentGraph(root_graph);
  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  return root_graph;
}

const std::string FAKE_REMOTE_LOOKUP_UNIQUED = "FakeRemoteLookupUniqued";
// Es cluster config for ES deploy
static string cluster_spec_str = "{\"psNum\":1, \"workerNum\":1, "
                                 "\"psCluster\":[{\"name\":\"ps0\",\"id\":0, "
                                 "\"ctrlPanel\":{\"ipaddr\":\"172.16.10.24\",\"availPorts\":[\"10023\",\"2000~29999\"]},"
                                 "\"dataPanel\":{\"ipaddr\":\"172.16.10.24\",\"availPorts\":[\"10023\",\"2000~29999\"]}}],"
                                 "\"workerCluster\":[{\"name\":\"worker0\",\"id\":0,"
                                 "\"ctrlPanel\":{\"ipaddr\":\"172.16.10.24\",\"availPorts\":[\"10023\",\"2000~29999\"]},"
                                 "\"dataPanel\":{\"ipaddr\":\"172.16.10.24\",\"availPorts\":[\"10023\",\"2000~29999\"]}}]}";
// Utils for set list attr for ES op
static Status SetNodeListAttr(const ComputeGraphPtr &root_graph) {
  std::map<string, std::vector<int64_t>> opt_attr_map = {{"embedding_dim", {4}},
                                                         {"padding_key", {0}},
                                                         {"completion_key", {0}},
                                                         {"mask_zero", {0}},
                                                         {"padding_key_mask", {1}},
                                                         {"completion_key_mask", {1}}};
  std::map<string, std::vector<int64_t>> adamw_attr_map = {{"embedding_dim", {4}},
                                                           {"padding_key", {0}},
                                                           {"completion_key", {0}},
                                                           {"amsgrad", {0}},
                                                           {"maximize", {0}},
                                                           {"mask_zero", {0}},
                                                           {"padding_key_mask", {0}},
                                                           {"completion_key_mask", {0}}};
  std::map<string, std::vector<int64_t>> lookup_attr_int_map = {{"embedding_dim", {4}},
                                                                {"value_total_len", {12}},
                                                                {"seed", {0}},
                                                                {"seed2", {0}},
                                                                {"filter_freq", {0}},
                                                                {"default_key_or_value", {0}},
                                                                {"default_key", {0}},
                                                                {"completion_key", {0}},
                                                                {"completion_key_mask", {0}}};
  std::map<string, std::vector<float32_t>> lookup_attr_float_map = {{"constant_value", {1.1}},
                                                                    {"min", {1.1}},
                                                                    {"max", {1.1}},
                                                                    {"mu", {0}},
                                                                    {"sigma", {1}},
                                                                    {"default_value", {1}},
                                                                    {"optimizer_params", {1}}};
  std::map<string, std::vector<string>> lookup_attr_str_map = {{"initializer_mode", {"const"}},
                                                               {"filter_mode", {"no_filter"}},
                                                               {"optimizer_mode", {"adam"}}};
  std::map<string, std::vector<int64_t>> infer_lookup_attr_int_map = {{"embedding_dim", {4}}};
  std::map<string, std::vector<float32_t>> infer_lookup_attr_float_map = {{"default_value", {0}}};
  for (auto &node : root_graph->GetDirectNode()) {
    if ((node->GetType() == EMBEDDING_APPLY_ADAM) || (node->GetType() == EMBEDDING_APPLY_ADA_GRAD) ||
        (node->GetType() == EMBEDDING_APPLY_SGD) || (node->GetType() == EMBEDDING_APPLY_RMSPROP) ||
        (node->GetType() == EMBEDDING_APPLY_FTRL)) {
      for (const auto& it : opt_attr_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
    } else if ((node->GetType() == EMBEDDING_TABLE_FIND_AND_INIT) || (node->GetType() == FAKE_REMOTE_LOOKUP_UNIQUED)) {
      for (const auto& it : lookup_attr_int_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
      for (const auto& it : lookup_attr_float_map) {
        (void)AttrUtils::SetListFloat(node->GetOpDesc(), it.first, it.second);
      }
      for (const auto& it : lookup_attr_str_map) {
        (void)AttrUtils::SetListStr(node->GetOpDesc(), it.first, it.second);
      }
    } else if (node->GetType() == EMBEDDING_APPLY_ADAM_W) {
      for (const auto& it : adamw_attr_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
    } else if (node->GetType() == EMBEDDING_TABLE_FIND) {
      for (const auto& it : infer_lookup_attr_int_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
      for (const auto& it : infer_lookup_attr_float_map) {
        (void)AttrUtils::SetListFloat(node->GetOpDesc(), it.first, it.second);
      }
    }
  }
  return SUCCESS;
}

static ComputeGraphPtr BuildEmbeddingComputeGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);

  DEF_GRAPH(root_graph_def) {
    const auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND)
                            .InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4);
    const auto fake_op = OP_CFG("FakeOpNpu")
                             .InCnt(1)
                             .OutCnt(1)
                             .TensorDesc(FORMAT_ND, DT_INT32, {16})
                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU");
    CHAIN(NODE("table_id", const_op)->EDGE(0,0)->
          NODE("lookup", lookup)->EDGE(0,0)->
          NODE("fp", fake_op)->EDGE(0,0)->
          NODE("node_output", NETOUTPUT)
    );
    CHAIN(NODE("keys", data)->EDGE(0,1)->NODE("lookup", lookup));

  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildRemoteLookupComputeGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  TensorUtils::SetSize(tensor_desc, sizeof(uint32_t));
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);

  DEF_GRAPH(root_graph_def) {
    const auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto lookup = OP_CFG(HCOMREMOTELOOKUP).InCnt(2).OutCnt(1);
    CHAIN(NODE("keys", data)->EDGE(0,0)->
          NODE("lookup", lookup)->EDGE(0,0)->
          NODE("node_output", NETOUTPUT)
    );
    CHAIN(NODE("table_id", const_op)->EDGE(0,1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);

  const auto &keys_node = root_graph->FindNode("keys");
  GeTensorDesc input_data_tensor_desc(GeShape({1}), FORMAT_ND, DT_INT64);
  keys_node->GetOpDesc()->UpdateInputDesc(0, input_data_tensor_desc);
  keys_node->GetOpDesc()->UpdateOutputDesc(0, input_data_tensor_desc);
  keys_node->GetOpDesc()->SetInputOffset({0});
  keys_node->GetOpDesc()->SetOutputOffset({8});

  const auto &lookup_node = root_graph->FindNode("lookup");
  GeTensorDesc lookup_data_tensor_desc(GeShape({1}), FORMAT_ND, DT_INT64);
  lookup_node->GetOpDesc()->UpdateInputDesc(0, lookup_data_tensor_desc);
  lookup_node->GetOpDesc()->UpdateInputDesc(1, lookup_data_tensor_desc);
  lookup_node->GetOpDesc()->UpdateOutputDesc(0, lookup_data_tensor_desc);
  lookup_node->GetOpDesc()->SetInputOffset({16, 24});
  lookup_node->GetOpDesc()->SetOutputOffset({32});
  lookup_node->GetOpDesc()->SetOpKernelLibName("AIcoreEngine");
  lookup_node->GetOpDesc()->SetOpEngineName("DNN_HCCL");

  const auto &table_id_node = root_graph->FindNode("table_id");
  table_id_node->GetOpDesc()->SetOutputOffset({40});
  table_id_node->GetOpDesc()->UpdateOutputDesc(0, tensor_desc);

  const auto &out_put_node = root_graph->FindNode("node_output");
  GeTensorDesc output_data_tensor_desc(GeShape({1}), FORMAT_ND, DT_INT64);
  out_put_node->GetOpDesc()->UpdateInputDesc(0, output_data_tensor_desc);
  out_put_node->GetOpDesc()->UpdateOutputDesc(0, output_data_tensor_desc);
  out_put_node->GetOpDesc()->SetInputOffset({48});
  out_put_node->GetOpDesc()->SetOutputOffset({56});
  out_put_node->GetOpDesc()->SetSrcName({"lookup1"});
  out_put_node->GetOpDesc()->SetSrcIndex({0});
  return root_graph;
}

static ComputeGraphPtr BuildTwoApplyAdamComputeGraph(bool contains_noop) {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor)
                               .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  const auto table_id3 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id4 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step1 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor)
                                .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP)
                                  .OutCnt(1)
                                  .Weight(float_const_tensor)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  DEF_GRAPH(root_graph_def) {
      const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto beta1_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, {})
                                   .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto beta2_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                   .TensorDesc(FORMAT_ND, DT_FLOAT, {});
      const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
      const auto apply_adam = OP_CFG(EMBEDDING_APPLY_ADAM).InCnt(9).OutCnt(1).Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                  .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                  .Attr(ATTR_NAME_TAG_ID, 1)
                                  .Attr("_padding_key", 1)
                                  .Attr("_embedding_flags", 1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                              .InCnt(2)
                              .OutCnt(1)
                              .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                              .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                              .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                              .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                              .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      if (contains_noop) {
        CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
              NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
              NODE("adam", apply_adam)->CTRL_EDGE()->
              NODE("noop", NOOP)->CTRL_EDGE()->
              NODE("node_output", NETOUTPUT));
      } else {
        CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
              NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
              NODE("adam", apply_adam)->CTRL_EDGE()->
              NODE("node_output", NETOUTPUT));
      }
      CHAIN(NODE("beta1_power", beta1_power)->EDGE(0, 1)->NODE("adam", apply_adam));
      CHAIN(NODE("beta2_power", beta2_power)->EDGE(0, 2)->NODE("adam", apply_adam));
      CHAIN(NODE("lr", float_const_op)->EDGE(0, 3)->NODE("adam", apply_adam));
      CHAIN(NODE("beta1", float_const_op)->EDGE(0, 4)->NODE("adam", apply_adam));
      CHAIN(NODE("beta2", float_const_op)->EDGE(0, 5)->NODE("adam", apply_adam));
      CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 6)->NODE("adam", apply_adam));
      CHAIN(NODE("grad", grad)->EDGE(0, 7)->NODE("adam", apply_adam));
      CHAIN(NODE("keys", keys)->EDGE(0, 8)->NODE("adam", apply_adam));
      CHAIN(NODE("es_global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));

      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));

      const auto table_to_res1 = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto beta1_power1 = OP_CFG(VARIABLE).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, {})
          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto beta2_power1 = OP_CFG(VARIABLE).InCnt(0).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
          .TensorDesc(FORMAT_ND, DT_FLOAT, {});
      const auto keys1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
      const auto apply_adam1 = OP_CFG(EMBEDDING_APPLY_ADAM).InCnt(9).OutCnt(1).Attr(ATTR_NAME_MAX_KEY_NUM, 100)
          .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
          .Attr(ATTR_NAME_TAG_ID, 1)
          .Attr("_padding_key", 1)
          .Attr("_embedding_flags", 1)
          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto lookup1 = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                               .InCnt(2)
                               .OutCnt(1)
                               .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                               .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                               .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                               .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                               .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto grad1 = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      if (contains_noop) {
        CHAIN(NODE("table_id3", table_id3)->EDGE(0, 0)->
            NODE("table_to_resource1", table_to_res1)->EDGE(0, 0)->
            NODE("adam1", apply_adam1)->CTRL_EDGE()->
            NODE("NoOp1", NOOP)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
      } else {
        CHAIN(NODE("table_id3", table_id3)->EDGE(0, 0)->
            NODE("table_to_resource1", table_to_res1)->EDGE(0, 0)->
            NODE("adam1", apply_adam1)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
      }
      CHAIN(NODE("beta1_power1", beta1_power1)->EDGE(0, 1)->NODE("adam1", apply_adam1));
      CHAIN(NODE("beta2_power1", beta2_power1)->EDGE(0, 2)->NODE("adam1", apply_adam1));
      CHAIN(NODE("lr1", float_const_op)->EDGE(0, 3)->NODE("adam1", apply_adam1));
      CHAIN(NODE("beta11", float_const_op)->EDGE(0, 4)->NODE("adam1", apply_adam1));
      CHAIN(NODE("beta21", float_const_op)->EDGE(0, 5)->NODE("adam1", apply_adam1));
      CHAIN(NODE("epsilon1", float_const_op)->EDGE(0, 6)->NODE("adam1", apply_adam1));
      CHAIN(NODE("grad1", grad1)->EDGE(0, 7)->NODE("adam1", apply_adam1));
      CHAIN(NODE("keys1", keys1)->EDGE(0, 8)->NODE("adam1", apply_adam1));
      CHAIN(NODE("es_global_step1", global_step1)->EDGE(0, 9)->NODE("adam1", apply_adam1));

      CHAIN(NODE("table_id4", table_id4)->EDGE(0, 0)->NODE("lookup1", lookup1)->EDGE(0, 0)->NODE("grad1", grad1));
      CHAIN(NODE("keys1", keys1)->EDGE(0, 1)->NODE("lookup1", lookup1));
    };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdamComputeGraph(bool is_ok_graph, bool contain_fm, bool contains_multi_table) {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                           .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);

  const auto table_id3 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(uint_const_tensor);
  const auto table_id4 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                             .Weight(uint_const_tensor);
  const auto global_step2 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(uint_const_tensor);
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                                .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                                       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto beta1_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
                                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                             .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto beta2_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
                                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                             .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto apply_adam = OP_CFG(EMBEDDING_APPLY_ADAM).InCnt(9).OutCnt(1)
                                                        .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                                        .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                                        .Attr(ATTR_NAME_TAG_ID, 1)
                                                        .Attr("_padding_key", 1)
                                                        .Attr("_embedding_flags", 1)
                                                        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                                                             .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                                             .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                                             .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                                                             .Attr( ATTR_NAME_EXECUTE_TIMES, 1)
                                                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

    const auto table_to_res2 = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto beta1_power2 = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
        .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto beta2_power2 = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
        .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto new_keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1);
    const auto apply_adam2 = OP_CFG(EMBEDDING_APPLY_ADAM).InCnt(9).OutCnt(1)
        .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
        .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
        .Attr(ATTR_NAME_TAG_ID, 1)
        .Attr("_padding_key", 1)
        .Attr("_embedding_flags", 1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup2 = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
        .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
        .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
        .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
        .Attr( ATTR_NAME_EXECUTE_TIMES, 1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad2 = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("adam", apply_adam)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
      if (contains_multi_table) {
        CHAIN(NODE("table_id3", table_id3)->EDGE(0, 0)->
              NODE("table_to_resource2", table_to_res2)->EDGE(0, 0)->
              NODE("adam2", apply_adam2)->CTRL_EDGE()->
              NODE("node_output", NETOUTPUT));
      }
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("adam", apply_adam)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    }
    CHAIN(NODE("beta1_power", beta1_power)->EDGE(0, 1)->NODE("adam", apply_adam));
    CHAIN(NODE("beta2_power", beta2_power)->EDGE(0, 2)->NODE("adam", apply_adam));
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 3)->NODE("adam", apply_adam));
    CHAIN(NODE("beta1", float_const_op)->EDGE(0, 4)->NODE("adam", apply_adam));
    CHAIN(NODE("beta2", float_const_op)->EDGE(0, 5)->NODE("adam", apply_adam));
    CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 6)->NODE("adam", apply_adam));
    CHAIN(NODE("grad", grad)->EDGE(0, 7)->NODE("adam", apply_adam));
    CHAIN(NODE("keys", keys)->EDGE(0, 8)->NODE("adam", apply_adam));
    CHAIN(NODE("es_global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));
    CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    if (contains_multi_table) {
      CHAIN(NODE("beta1_power2", beta1_power2)->EDGE(0, 1)->NODE("adam2", apply_adam2));
      CHAIN(NODE("beta2_power2", beta2_power2)->EDGE(0, 2)->NODE("adam2", apply_adam2));
      CHAIN(NODE("lr2", float_const_op)->EDGE(0, 3)->NODE("adam2", apply_adam2));
      CHAIN(NODE("beta12", float_const_op)->EDGE(0, 4)->NODE("adam2", apply_adam2));
      CHAIN(NODE("beta22", float_const_op)->EDGE(0, 5)->NODE("adam2", apply_adam2));
      CHAIN(NODE("epsilon2", float_const_op)->EDGE(0, 6)->NODE("adam2", apply_adam2));
      CHAIN(NODE("grad2", grad2)->EDGE(0, 7)->NODE("adam2", apply_adam2));
      CHAIN(NODE("keys2", new_keys)->EDGE(0, 8)->NODE("adam2", apply_adam2));
      CHAIN(NODE("es_global_step2", global_step2)->EDGE(0, 9)->NODE("adam2", apply_adam2));
      CHAIN(NODE("table_id4", table_id4)->EDGE(0, 0)->NODE("lookup2", lookup2)->EDGE(0, 0)->NODE("grad2", grad2));
      CHAIN(NODE("keys2", new_keys)->EDGE(0, 1)->NODE("lookup2", lookup2));
    }
    if (contain_fm) {
      const auto keys2 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1);
      const auto feature_map = OP_CFG(EMBEDDING_FEATURE_MAPPING_V2).InCnt(1).OutCnt(1)
                                   .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
                                   .TensorDesc(FORMAT_ND, DT_INT32, {16});
      const auto feature_map_insert = OP_CFG(EMBEDDING_FEATURE_MAPPING_INSERT)
                                          .InCnt(1).OutCnt(1)
                                          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
                                          .TensorDesc(FORMAT_ND, DT_INT32, {16});
      CHAIN(NODE("key2", keys2)->EDGE(0, 0)->NODE("fm", feature_map)->EDGE(0, 0)->NODE("fm_insert", feature_map_insert)
                ->CTRL_EDGE()->NODE("node_output", NETOUTPUT));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdamAndLrComputeGraph(bool is_ok_graph) {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(uint_const_tensor);
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(2)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto beta1_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto beta2_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto ex_lr = OP_CFG(EXPONENTIAL_DECAY_LR).InCnt(4).OutCnt(1)
                           .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto apply_adam = OP_CFG(EMBEDDING_APPLY_ADAM).InCnt(9).OutCnt(1)
                                .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                .Attr(ATTR_NAME_TAG_ID, 1)
                                .Attr("_padding_key", 1)
                                .Attr("_embedding_flags", 1)
                                .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_TAG_ID, 1)
                            .Attr("_padding_key", 1)
                            .Attr("_embedding_flags", 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
           NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
           NODE("adam", apply_adam)->CTRL_EDGE()->
           NODE("node_output", NETOUTPUT));
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
           NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
           NODE("ex_lr", ex_lr)->EDGE(0, 3)->
           NODE("adam", apply_adam)->CTRL_EDGE()->
           NODE("node_output", NETOUTPUT));
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("ex_lr", ex_lr)->EDGE(0, 0)->
            NODE("adam", apply_adam)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    }
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("ex_lr", ex_lr));
    CHAIN(NODE("decay_rate", float_const_op)->EDGE(0, 2)->NODE("ex_lr", ex_lr));
    CHAIN(NODE("decay_steps", float_const_op)->EDGE(0, 3)->NODE("ex_lr", ex_lr));

    CHAIN(NODE("beta1_power", beta1_power)->EDGE(0, 1)->NODE("adam", apply_adam));
    CHAIN(NODE("beta2_power", beta2_power)->EDGE(0, 2)->NODE("adam", apply_adam));

    CHAIN(NODE("beta1", float_const_op)->EDGE(0, 4)->NODE("adam", apply_adam));
    CHAIN(NODE("beta2", float_const_op)->EDGE(0, 5)->NODE("adam", apply_adam));
    CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 6)->NODE("adam", apply_adam));
    CHAIN(NODE("grad", grad)->EDGE(0, 7)->NODE("adam", apply_adam));
    CHAIN(NODE("keys", keys)->EDGE(0, 8)->NODE("adam", apply_adam));
    CHAIN(NODE("es_global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));
    CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildHostUniqComputeGraph(bool is_ok_graph) {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(uint_const_tensor);
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto beta1_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto beta2_power = OP_CFG(VARIABLE).InCnt(0).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto gather = OP_CFG("FakeOpNpu1").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    const auto apply_adam = OP_CFG(EMBEDDING_APPLY_ADAM)
                                .InCnt(9)
                                .OutCnt(1)
                                .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                .Attr(ATTR_NAME_TAG_ID, 1)
                                .Attr("_padding_key", 1)
                                .Attr("_embedding_flags", 1)
                                .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(FAKE_REMOTE_LOOKUP_UNIQUED)
                            .InCnt(2)
                            .OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("adam", apply_adam)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("adam", apply_adam)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    }
    CHAIN(NODE("beta1_power", beta1_power)->EDGE(0, 1)->NODE("adam", apply_adam));
    CHAIN(NODE("beta2_power", beta2_power)->EDGE(0, 2)->NODE("adam", apply_adam));
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 3)->NODE("adam", apply_adam));
    CHAIN(NODE("beta1", float_const_op)->EDGE(0, 4)->NODE("adam", apply_adam));
    CHAIN(NODE("beta2", float_const_op)->EDGE(0, 5)->NODE("adam", apply_adam));
    CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 6)->NODE("adam", apply_adam));
    CHAIN(NODE("grad", grad)->EDGE(0, 7)->NODE("adam", apply_adam));
    CHAIN(NODE("keys", keys)->NODE("gather", gather)->EDGE(0, 8)->NODE("adam", apply_adam));
    CHAIN(NODE("es_global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));
    CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
                            };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdaGradComputeGraph() {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                               .Weight(uint_const_tensor);
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                                .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                                       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto apply_ada_grad = OP_CFG(EMBEDDING_APPLY_ADA_GRAD).InCnt(5).OutCnt(1)
                                    .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                    .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                    .Attr(ATTR_NAME_TAG_ID, 1)
                                    .Attr("_padding_key", 1)
                                    .Attr("_embedding_flags", 1)
                                    .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
          NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
          NODE("ada_grad", apply_ada_grad)->CTRL_EDGE()->
          NODE("node_output", NETOUTPUT));
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("grad", grad)->EDGE(0, 2)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 3)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("es_global_step", global_step)->EDGE(0, 4)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdamWComputeGraph() {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP)
                             .OutCnt(1)
                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP)
                               .OutCnt(1)
                               .Weight(uint_const_tensor)
                               .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP)
                                  .OutCnt(1)
                                  .Weight(float_const_tensor)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  DEF_GRAPH(root_graph_def) {
      const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE)
                                  .InCnt(1)
                                  .OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto beta1_power = OP_CFG(VARIABLE)
                                   .InCnt(0)
                                   .OutCnt(1)
                                   .TensorDesc(FORMAT_ND, DT_FLOAT, {})
                                   .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto beta2_power = OP_CFG(VARIABLE)
                                   .InCnt(0)
                                   .OutCnt(1)
                                   .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                                   .TensorDesc(FORMAT_ND, DT_FLOAT, {});
      const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
      const auto apply_adam_w = OP_CFG(EMBEDDING_APPLY_ADAM_W)
                                    .InCnt(12)
                                    .OutCnt(1)
                                    .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                    .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                    .Attr(ATTR_NAME_TAG_ID, 0)
                                    .Attr("_padding_key", 1)
                                    .Attr("_embedding_flags", 1)
                                    .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                              .InCnt(2)
                              .OutCnt(1)
                              .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                              .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                              .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                              .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                              .Attr(ATTR_NAME_EXECUTE_TIMES, 2);
      const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("adam_w", apply_adam_w)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
      CHAIN(NODE("beta1_power", beta1_power)->EDGE(0, 1)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("beta2_power", beta2_power)->EDGE(0, 2)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("lr", float_const_op)->EDGE(0, 3)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("beta1", float_const_op)->EDGE(0, 4)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("beta2", float_const_op)->EDGE(0, 5)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("weight_decay", float_const_op)->EDGE(0, 6)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 7)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("grad", grad)->EDGE(0, 8)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("keys", keys)->EDGE(0, 9)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("max_grad_norm", float_const_op)->EDGE(0, 10)->NODE("adam_w", apply_adam_w));
      CHAIN(NODE("es_global_step", global_step)->EDGE(0, 11)->NODE("adam_w", apply_adam_w));

      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplySgdComputeGraph() {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                               .Weight(uint_const_tensor);

  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto apply_sgd = OP_CFG(EMBEDDING_APPLY_SGD)
                               .InCnt(4)
                               .OutCnt(1)
                               .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                               .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                               .Attr(ATTR_NAME_TAG_ID, 1)
                               .Attr("_padding_key", 1)
                               .Attr("_embedding_flags", 1)
                               .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                            .InCnt(2)
                            .OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
          NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
          NODE("apply_sgd", apply_sgd)->CTRL_EDGE()->
          NODE("node_output", NETOUTPUT));
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("grad", grad)->EDGE(0, 2)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("keys", keys)->EDGE(0, 3)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("es_global_step", global_step)->EDGE(0, 4)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildNewApplySgdComputeGraph() {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                               .Weight(uint_const_tensor);
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
      const auto apply_sgd = OP_CFG(EMBEDDING_APPLY_SGD)
                                 .InCnt(4)
                                 .OutCnt(1)
                                 .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                 .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                 .Attr(ATTR_NAME_TAG_ID, 1)
                                 .Attr("_padding_key", 1)
                                 .Attr("_embedding_flags", 1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                              .InCnt(2)
                              .OutCnt(1)
                              .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                              .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                              .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                              .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                              .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("apply_sgd", apply_sgd)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
      CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("apply_sgd", apply_sgd));
      CHAIN(NODE("grad", grad)->EDGE(0, 2)->NODE("apply_sgd", apply_sgd));
      CHAIN(NODE("keys", keys)->EDGE(0, 3)->NODE("apply_sgd", apply_sgd));
      CHAIN(NODE("es_global_step", global_step)->EDGE(0, 4)->NODE("apply_sgd", apply_sgd));
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyRmspropComputeGraph() {
  uint32_t uint_value = 1;
  GeTensorDesc uint_tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr uint_const_tensor = MakeShared<GeTensor>(uint_tensor_desc,
                                                       reinterpret_cast<uint8_t *>(&uint_value), sizeof(uint32_t));
  const auto table_id1 = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                             .Weight(uint_const_tensor);
  const auto table_id2 = OP_CFG(CONSTANTOP).OutCnt(1).Weight(uint_const_tensor);
  const auto global_step = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                               .Weight(uint_const_tensor);
  float float_value = 1.0;
  GeTensorDesc float_tensor_desc(GeShape(), FORMAT_ND, DT_FLOAT);
  GeTensorPtr float_const_tensor = MakeShared<GeTensor>(float_tensor_desc,
                                                        reinterpret_cast<uint8_t *>(&float_value), sizeof(float));
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(float_const_tensor);
  DEF_GRAPH(root_graph_def) {
    const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto apply_rmsprop = OP_CFG(EMBEDDING_APPLY_RMSPROP)
                                   .InCnt(7)
                                   .OutCnt(1)
                                   .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                   .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                   .Attr(ATTR_NAME_TAG_ID, 1)
                                   .Attr("_padding_key", 1)
                                   .Attr("_embedding_flags", 1)
                                   .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                            .InCnt(2)
                            .OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
          NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
          NODE("rmsprop", apply_rmsprop)->CTRL_EDGE()->
          NODE("node_output", NETOUTPUT));
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("rho", float_const_op)->EDGE(0, 2)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("momentum", float_const_op)->EDGE(0, 3)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 4)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("grad", grad)->EDGE(0, 5)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("keys", keys)->EDGE(0, 6)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("es_global_step", global_step)->EDGE(0, 7)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildEmbeddingSaveGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor)
                                          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  const auto data = OP_CFG(DATA).Attr(ATTR_NAME_INDEX, 0);
  DEF_GRAPH(root_graph_def) {
    auto save = OP_CFG(EMBEDDING_TABLE_EXPORT).InCnt(4).OutCnt(2);
    auto var_export = OP_CFG(EMBEDDING_COMPUTE_VAR_EXPORT).InCnt(4).OutCnt(1);
    CHAIN(NODE("file_path", const_op)->EDGE(0, 0)->NODE("save", save)->EDGE(0,0)->
          NODE("var_export", var_export)->EDGE(0,0)->NODE("node_output", NETOUTPUT));
    CHAIN(NODE("ps_id", const_op)->EDGE(0, 1)->NODE("save", save));
    CHAIN(NODE("ps_id", const_op)->EDGE(1, 1)->NODE("var_export", var_export));
    CHAIN(NODE("table_id", const_op)->EDGE(0, 2)->NODE("save", save));
    CHAIN(NODE("table_id", const_op)->EDGE(1, 2)->NODE("var_export", var_export));
    CHAIN(NODE("global_step", data)->EDGE(0, 3)->NODE("save", save));
    CHAIN(NODE("global_step", data)->EDGE(0, 3)->NODE("var_export", var_export));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  return root_graph;
}

static ComputeGraphPtr BuildEmbeddingRestoreGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);
  const auto data = OP_CFG(DATA).Attr(ATTR_NAME_INDEX, 0);
  DEF_GRAPH(root_graph_def) {
    auto import = OP_CFG(EMBEDDING_TABLE_IMPORT).InCnt(4).OutCnt(1);
    CHAIN(NODE("file_path", const_op)->EDGE(0, 0)->NODE("import", import)->EDGE(0,0)->NODE("node_output", NETOUTPUT));
    CHAIN(NODE("ps_id", const_op)->EDGE(0, 1)->NODE("import", import));
    CHAIN(NODE("table_id", const_op)->EDGE(0, 2)->NODE("import", import));
    CHAIN(NODE("global_step", data)->EDGE(0, 3)->NODE("import", import));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  return root_graph;
}

static ComputeGraphPtr BuildEmbeddingEvictGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor)
                                          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  const auto table_to_res = OP_CFG(TABLE_TO_RESOURCE).InCnt(1).OutCnt(1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
  DEF_GRAPH(root_graph_def) {
    auto evict = OP_CFG(EMBEDDING_TABLE_EVICT).InCnt(2).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    CHAIN(NODE("table_id", const_op)->EDGE(0, 0)->
          NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
          NODE("evict", evict)->EDGE(0,0)->
          NODE("node_output", NETOUTPUT));
    CHAIN(NODE("global_step", const_op)->EDGE(0, 1)->NODE("evict", evict));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  return root_graph;
}

void *mock_handle = nullptr;
void *mock_method = nullptr;

class ExchangeServiceMock : public ExchangeService {
 public:
  Status CreateQueue(int32_t device_id,
                     const string &name,
                     const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override {
    return 0;
  }

  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, const FillFunc &fill_func,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status DestroyQueue(int32_t device_id, uint32_t queue_id) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, const void *data, size_t size,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const std::vector<BuffInfo> &buffs,
                 const ControlInfo &control_info) {
    return 0;
  }
  Status Peek(int32_t device_id, uint32_t queue_id, size_t &size) override {
    return 0;
  }

  Status DequeueTensor(const int32_t device_id, const uint32_t queue_id, GeTensor &tensor,
                       ControlInfo &control_info) override {
    return 0;
  }

  Status DequeueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t *m_buf, int32_t timeout) override {
    return 0;
  }

  void ResetQueueInfo(const int32_t device_id, const uint32_t queue_id) override {
    return;
  }

  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) {
    return 0;
  }

  MOCK_METHOD5(Dequeue, Status(int32_t, uint32_t, void *, size_t, ExchangeService::ControlInfo &));
};

Status DequeueNoTilingStub(int32_t device_id, uint32_t queue_id, void *data, size_t size,
                           ExchangeService::ControlInfo &control_info) {
  RuntimeTensorDesc mbuf_tensor_desc;
  mbuf_tensor_desc.shape[0] = 4;
  mbuf_tensor_desc.shape[1] = 1;
  mbuf_tensor_desc.shape[2] = 1;
  mbuf_tensor_desc.shape[3] = 224;
  mbuf_tensor_desc.shape[4] = 224;
  mbuf_tensor_desc.dtype = static_cast<int64_t>(DT_INT64);
  mbuf_tensor_desc.data_addr = static_cast<int64_t>(reinterpret_cast<intptr_t>(data));
  if (memcpy_s(data, sizeof(RuntimeTensorDesc), &mbuf_tensor_desc, sizeof(RuntimeTensorDesc)) != EOK) {
    printf("Failed to copy mbuf data, dst size:%zu, src size:%zu\n", size, sizeof(RuntimeTensorDesc));
    return FAILED;
  }
  return 0;
}

class ModelDeployerMock : public ModelDeployer {
 public:
  Status DeployModel(const FlowModelPtr &flow_model,
                     const vector<uint32_t> &input_queue_ids,
                     const vector<uint32_t> &output_queue_ids,
                     DeployResult &deploy_result) override {
    deploy_result.input_queue_attrs = {{1, 0, 0}, {2, 0, 0}, {3, 0, 0}};
    deploy_result.broadcast_input_queue_attrs.resize(3);
    deploy_result.output_queue_attrs = {{4, 0, 0}};
    return SUCCESS;
  }

  Status Undeploy(uint32_t model_id) override {
    return SUCCESS;
  }
};

class ExecutionRuntimeMock : public ExecutionRuntime {
 public:
  Status Initialize(const map<std::string, std::string> &options) override {
    return 0;
  }
  Status Finalize() override {
    return 0;
  }
  ModelDeployer &GetModelDeployer() override {
    return model_deployer_;
  }
  ExchangeService &GetExchangeService() override {
    return exchange_service_;
  }
 public:
  ExchangeServiceMock exchange_service_;
  ModelDeployerMock model_deployer_;
};

Status InitializeHeterogeneousRuntime(const std::map<std::string, std::string> &options) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  return SUCCESS;
}

class ExecutionRuntimeLocalMock : public ExecutionRuntime {
 public:
  Status Initialize(const map<std::string, std::string> &options) override {
    return 0;
  }
  Status Finalize() override {
    return 0;
  }
  ModelDeployer &GetModelDeployer() override {
    return model_deployer_;
  }
  ExchangeService &GetExchangeService() override {
    return exchange_service_;
  }

 public:
  LocalExchangeService exchange_service_;
  ModelDeployerMock model_deployer_;
};

Status InitializeHeterogeneousRuntimeLocal(const std::map<std::string, std::string> &options) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeLocalMock>());
  return SUCCESS;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return mock_handle;
  }
  void *DlSym(void *handle, const char *func_name) override {
    return mock_method;
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};

class MockRuntime : public RuntimeStub {
 public:
  rtError_t rtGetIsHeterogenous(int32_t *heterogeneous) override {
    *heterogeneous = 1;
    return RT_ERROR_NONE;
  }
};

}  // namespace
class HeterogeneousRuntimeTest : public testing::Test {
  void SetUp() {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }
  void TearDown() {
    ExecutionRuntime::FinalizeExecutionRuntime();
    MmpaStub::GetInstance().Reset();
    mock_handle = nullptr;
    mock_method = nullptr;
    RuntimeStub::Reset();
  }
};

TEST_F(HeterogeneousRuntimeTest, TestInitHeterogeneousRuntime) {
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), FAILED); // error load so
  mock_handle = (void *) 0xffffffff;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), FAILED); // error find init func
}

TEST_F(HeterogeneousRuntimeTest, TestTimeBatchPass) {
  mock_handle = (void *)0xffffffff;
  mock_method = (void *)&InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildBatchComputeGraph(true, BatchType::kTimeBatch);

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      "UDF", []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(HeterogeneousRuntimeTest, TestCountBatchPass) {
  mock_handle = (void *)0xffffffff;
  mock_method = (void *)&InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildBatchComputeGraph(true, BatchType::kCountBatch);

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      "UDF", []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(HeterogeneousRuntimeTest, TestDeployModel) {
  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD);
  auto add_2 = OP_CFG(ADD);
  auto data1 = OP_CFG(DATA);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  auto graph = ToGeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
  }
  auto runtime = (ExecutionRuntimeMock *)ExecutionRuntime::GetInstance();
  EXPECT_CALL(runtime->exchange_service_, Dequeue).WillRepeatedly(Return(SUCCESS));

  std::vector<Tensor> output_tensors;
  ret = session.RunGraph(1, input_tensors, output_tensors);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(output_tensors.size(), 1);

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  auto callback = [&](Status status, std::vector<ge::Tensor> &outputs) {
    std::unique_lock<std::mutex> lk(mu);
    done = true;
    ret = status;
    cv.notify_all();
  };
  session.RunGraphAsync(1, input_tensors, callback);
  std::unique_lock<std::mutex> lk(mu);
  cv.wait_for(lk, std::chrono::seconds(5), [&]() {
    return done;
  });
  ASSERT_EQ(ret, SUCCESS);
}

/**
 * 用例描述：Session LoadGraph 接口加载普通的异构的 离线om
 *
 * 预置条件:
 * 1.包含不同异构模型的离线om
 *
 * 测试步骤：
 * 1. new session
 * 2. session加载有效包含异构的om
 *
 * 预期结果：
 * 1. 加载成功，异构模型加载成功
 */
TEST_F(HeterogeneousRuntimeTest, TestLoadModelFromFile) {
  const auto back_up = GetMutableGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&back_up](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.clear();
    for (const auto &ele : back_up) {
      global_options[ele.first] = ele.second;
    }
  });
  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options[OPTION_EXEC_MODEL_DEPLOY_MODE] = "SPMD";
    global_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0,1]";
  }
  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  map<std::string, std::string> options;
  Session session(options);
  auto ret = session.LoadGraph(0, options, "st_run_data/origin_model/flow_model.om");
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(HeterogeneousRuntimeTest, TestDeployModelNoTiling) {
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  RuntimeStub::SetInstance(std::make_shared<MockRuntime>());
  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto add_2 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data1 = OP_CFG(DATA).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  const auto SetUnknownOpKernelForNoTiling = [](const ComputeGraph::Vistor<NodePtr> &all_nodes) {
    GeTensorDesc tensor0(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor0_range;
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0.SetShapeRange(tensor0_range);
    TensorUtils::SetSize(tensor0, 501760);
    AttrUtils::SetBool(tensor0, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor0, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 0);
    std::vector<int64_t> max_shape_list = {1, 10, 224, 224};
    AttrUtils::SetListInt(tensor0, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    GeTensorDesc tensor1(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor1_range;
    tensor1_range.push_back(std::make_pair(1, 1));
    tensor1_range.push_back(std::make_pair(1, 10));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1.SetShapeRange(tensor1_range);
    TensorUtils::SetSize(tensor1, 501760);
    AttrUtils::SetBool(tensor1, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor1, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 1024);
    AttrUtils::SetListInt(tensor1, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    for (const auto &node : all_nodes) {
      const auto op_desc = node->GetOpDesc();
      if (op_desc->GetType() == DATA) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateOutputDesc(0, tensor0);
        op_desc->SetOutputOffset({2048});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
      } else if (op_desc->GetType() == ADD) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor0);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2048});
        op_desc->SetOutputOffset({2112});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
        vector<std::string> tiling_inline;
        vector<std::string> export_shape;
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        tiling_inline.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
        export_shape.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
      } else {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor1);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2112});
        op_desc->SetSrcName( { "add" } );
        op_desc->SetSrcIndex({ 0 });
      }
    }
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_NE(compute_graph, nullptr);
  SetUnknownOpKernelForNoTiling(compute_graph->GetDirectNode());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  map<AscendString, AscendString> options;
  options["ge.exec.enableFusion"] = "true";
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
  }

  auto runtime = (ExecutionRuntimeMock *)ExecutionRuntime::GetInstance();
  EXPECT_CALL(runtime->exchange_service_, Dequeue).WillRepeatedly(testing::Invoke(DequeueNoTilingStub));

  std::vector<Tensor> output_tensors;
  ret = session.RunGraph(1, input_tensors, output_tensors);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(output_tensors.size(), 1);
  DataFlowInfo data_flow_info;
  ret = session.FeedDataFlowGraph(1, input_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  std::vector<Tensor> fetch_output_tensors;
  ret = session.FetchDataFlowGraph(1, fetch_output_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(fetch_output_tensors.size(), 1);
  
  // feed empty data with eos
  data_flow_info.SetFlowFlags(1U);
  ret = session.FeedDataFlowGraph(1, {}, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  fetch_output_tensors.clear();
  ret = session.FetchDataFlowGraph(1, fetch_output_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(fetch_output_tensors.size(), 1);

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  auto callback = [&](Status status, std::vector<ge::Tensor> &outputs) {
    std::unique_lock<std::mutex> lk(mu);
    done = true;
    ret = status;
    cv.notify_all();
  };
  session.RunGraphAsync(1, input_tensors, callback);
  std::unique_lock<std::mutex> lk(mu);
  cv.wait_for(lk, std::chrono::seconds(5), [&]() {
    return done;
  });
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(HeterogeneousRuntimeTest, TestFeedDataWithoutRun) {
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  RuntimeStub::SetInstance(std::make_shared<MockRuntime>());
  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto add_2 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data1 = OP_CFG(DATA).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  const auto SetUnknownOpKernelForNoTiling = [](const ComputeGraph::Vistor<NodePtr> &all_nodes) {
    GeTensorDesc tensor0(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor0_range;
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0.SetShapeRange(tensor0_range);
    TensorUtils::SetSize(tensor0, 501760);
    AttrUtils::SetBool(tensor0, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor0, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 0);
    std::vector<int64_t> max_shape_list = {1, 10, 224, 224};
    AttrUtils::SetListInt(tensor0, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    GeTensorDesc tensor1(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor1_range;
    tensor1_range.push_back(std::make_pair(1, 1));
    tensor1_range.push_back(std::make_pair(1, 10));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1.SetShapeRange(tensor1_range);
    TensorUtils::SetSize(tensor1, 501760);
    AttrUtils::SetBool(tensor1, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor1, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 1024);
    AttrUtils::SetListInt(tensor1, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    for (const auto &node : all_nodes) {
      const auto op_desc = node->GetOpDesc();
      if (op_desc->GetType() == DATA) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateOutputDesc(0, tensor0);
        op_desc->SetOutputOffset({2048});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
      } else if (op_desc->GetType() == ADD) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor0);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2048});
        op_desc->SetOutputOffset({2112});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
        vector<std::string> tiling_inline;
        vector<std::string> export_shape;
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        tiling_inline.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
        export_shape.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
      } else {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor1);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2112});
        op_desc->SetSrcName( { "add" } );
        op_desc->SetSrcIndex({ 0 });
      }
    }
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_NE(compute_graph, nullptr);
  SetUnknownOpKernelForNoTiling(compute_graph->GetDirectNode());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  map<AscendString, AscendString> options;
  options["ge.exec.enableFusion"] = "true";
  options["ge.runFlag"] = "0";
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
  }

  auto runtime = (ExecutionRuntimeMock *)ExecutionRuntime::GetInstance();
  EXPECT_CALL(runtime->exchange_service_, Dequeue).WillRepeatedly(testing::Invoke(DequeueNoTilingStub));
  DataFlowInfo data_flow_info;
  ret = session.FeedDataFlowGraph(1, input_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
}


TEST_F(HeterogeneousRuntimeTest, TestFeedRawData) {
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  RuntimeStub::SetInstance(std::make_shared<MockRuntime>());
  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto add_2 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data1 = OP_CFG(DATA).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  const auto SetUnknownOpKernelForNoTiling = [](const ComputeGraph::Vistor<NodePtr> &all_nodes) {
    GeTensorDesc tensor0(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor0_range;
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0.SetShapeRange(tensor0_range);
    TensorUtils::SetSize(tensor0, 501760);
    AttrUtils::SetBool(tensor0, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor0, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 0);
    std::vector<int64_t> max_shape_list = {1, 10, 224, 224};
    AttrUtils::SetListInt(tensor0, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    GeTensorDesc tensor1(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor1_range;
    tensor1_range.push_back(std::make_pair(1, 1));
    tensor1_range.push_back(std::make_pair(1, 10));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1.SetShapeRange(tensor1_range);
    TensorUtils::SetSize(tensor1, 501760);
    AttrUtils::SetBool(tensor1, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor1, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 1024);
    AttrUtils::SetListInt(tensor1, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    for (const auto &node : all_nodes) {
      const auto op_desc = node->GetOpDesc();
      if (op_desc->GetType() == DATA) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateOutputDesc(0, tensor0);
        op_desc->SetOutputOffset({2048});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
      } else if (op_desc->GetType() == ADD) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor0);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2048});
        op_desc->SetOutputOffset({2112});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
        vector<std::string> tiling_inline;
        vector<std::string> export_shape;
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        tiling_inline.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
        export_shape.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
      } else {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor1);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2112});
        op_desc->SetSrcName( { "add" } );
        op_desc->SetSrcIndex({ 0 });
      }
    }
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_NE(compute_graph, nullptr);
  SetUnknownOpKernelForNoTiling(compute_graph->GetDirectNode());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  map<AscendString, AscendString> options;

  options["ge.exec.enableFusion"] = "true";
  Session session(options);
  DataFlowInfo data_flow_info;
  // graph node not exist
  ASSERT_EQ(session.FeedRawData(1, {}, 0, data_flow_info, 0), FAILED);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  std::vector<RawData> raw_datas;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
      RawData raw_data = {.addr = reinterpret_cast<const void *>(&data[0]), .len = 224 * 224 * sizeof(float)};
    raw_datas.emplace_back(raw_data);
  }

  auto runtime = (ExecutionRuntimeMock *)ExecutionRuntime::GetInstance();
  EXPECT_CALL(runtime->exchange_service_, Dequeue).WillRepeatedly(testing::Invoke(DequeueNoTilingStub));

  std::vector<Tensor> output_tensors;
  ret = session.RunGraph(1, input_tensors, output_tensors);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(output_tensors.size(), 1);
  ret = session.FeedRawData(1, raw_datas, 0, data_flow_info, 0);
  ASSERT_EQ(ret, SUCCESS);
  
  // feed empty data with eos
  data_flow_info.SetFlowFlags(1U);
  ret = session.FeedRawData(1, {}, 0, data_flow_info, 0);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(HeterogeneousRuntimeTest, TestDeployModel_local) {
  mock_handle = (void *)0xffffffff;
  mock_method = (void *)&InitializeHeterogeneousRuntimeLocal;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD);
  auto add_2 = OP_CFG(ADD);
  auto data1 = OP_CFG(DATA);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  auto graph = ToGeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
  }

  std::vector<Tensor> output_tensors;
  ret = session.RunGraph(1, input_tensors, output_tensors);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(output_tensors.size(), 1);

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  auto callback = [&](Status status, std::vector<ge::Tensor> &outputs) {
    std::unique_lock<std::mutex> lk(mu);
    done = true;
    ret = status;
    cv.notify_all();
  };
  session.RunGraphAsync(1, input_tensors, callback);
  std::unique_lock<std::mutex> lk(mu);
  cv.wait_for(lk, std::chrono::seconds(5), [&]() { return done; });
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(HeterogeneousRuntimeTest, TestDeployModelNoTiling_local) {
  RuntimeStub::SetInstance(std::make_shared<MockRuntime>());
  mock_handle = (void *)0xffffffff;
  mock_method = (void *)&InitializeHeterogeneousRuntimeLocal;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto add_2 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data1 = OP_CFG(DATA).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  const auto SetUnknownOpKernelForNoTiling = [](const ComputeGraph::Vistor<NodePtr> &all_nodes) {
    GeTensorDesc tensor0(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor0_range;
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0.SetShapeRange(tensor0_range);
    TensorUtils::SetSize(tensor0, 501760);
    AttrUtils::SetBool(tensor0, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor0, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 0);
    std::vector<int64_t> max_shape_list = {1, 10, 224, 224};
    AttrUtils::SetListInt(tensor0, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    GeTensorDesc tensor1(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor1_range;
    tensor1_range.push_back(std::make_pair(1, 1));
    tensor1_range.push_back(std::make_pair(1, 10));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1.SetShapeRange(tensor1_range);
    TensorUtils::SetSize(tensor1, 501760);
    AttrUtils::SetBool(tensor1, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor1, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 1024);
    AttrUtils::SetListInt(tensor1, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    for (const auto &node : all_nodes) {
      const auto op_desc = node->GetOpDesc();
      if (op_desc->GetType() == DATA) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateOutputDesc(0, tensor0);
        op_desc->SetOutputOffset({2048});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
      } else if (op_desc->GetType() == ADD) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor0);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2048});
        op_desc->SetOutputOffset({2112});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
        vector<std::string> tiling_inline;
        vector<std::string> export_shape;
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        tiling_inline.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
        export_shape.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
      } else {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor1);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2112});
        op_desc->SetSrcName({"add"});
        op_desc->SetSrcIndex({0});
      }
    }
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_NE(compute_graph, nullptr);
  SetUnknownOpKernelForNoTiling(compute_graph->GetDirectNode());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
  }

  std::vector<Tensor> output_tensors;
  ret = session.RunGraph(1, input_tensors, output_tensors);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(output_tensors.size(), 1);

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  auto callback = [&](Status status, std::vector<ge::Tensor> &outputs) {
    std::unique_lock<std::mutex> lk(mu);
    done = true;
    ret = status;
    cv.notify_all();
  };
  session.RunGraphAsync(1, input_tensors, callback);
  std::unique_lock<std::mutex> lk(mu);
  cv.wait_for(lk, std::chrono::seconds(5), [&]() { return done; });
  ASSERT_EQ(ret, SUCCESS);
}

void FakeEmbeddingEngine(GeRunningEnvFaker &ge_dev) {
  ge_dev.Reset()
        .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
        .Install(FakeEngine(kEngineNameAiCpu).KernelInfoStore(kEngineNameAiCpu))
        .Install(FakeEngine(kEngineNameAiCpuTf).KernelInfoStore(kEngineNameAiCpuTf))
        .Install(FakeEngine("DNN_VM_HOST_CPU").KernelInfoStore("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeEngine("DNN_VM_RTS").KernelInfoStore("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp("FakeOpNpu").InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp("FakeOpNpu1").InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(RECV).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(SEND).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(EMBEDDING_TABLE_FIND).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(FAKE_REMOTE_LOOKUP_UNIQUED).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_TABLE_FIND_AND_INIT).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_APPLY_ADAM).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_APPLY_ADAM_W).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_APPLY_ADA_GRAD).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_APPLY_SGD).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_APPLY_RMSPROP).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_APPLY_FTRL).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_TABLE_EXPORT).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EMBEDDING_TABLE_EVICT).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(TABLE_TO_RESOURCE).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(EXPONENTIAL_DECAY_LR).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(HCOMREMOTELOOKUP).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(HCOMCOLLREMOTELOOKUPPAIRED).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(HCOMCOLLREMOTELOOKUPUNIQUEDANDPAIRED).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(HCOMCOLLREMOTEUPDATEPAIRED).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(EMBEDDING_FEATURE_MAPPING_V2).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(EMBEDDING_FEATURE_MAPPING_INSERT).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(HCOMBROADCAST).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(HCOMGATHER).InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(PARTITIONEDCALL).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(VARIABLE).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(CONSTANT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(CONSTANTOP).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"));
}

TEST_F(HeterogeneousRuntimeTest, EmbeddingLookupPass_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "/st_run_data/", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildEmbeddingComputeGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainsHostUniqueFindAndAdamNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildHostUniqComputeGraph(true);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainsFindAndAdamNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplyAdamComputeGraph(true, false, false);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, IncrePsTableNum_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto graph = BuildTwoApplyAdamComputeGraph(false);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainsFindAndGradNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplyAdaGradComputeGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainsFindAndAdamWNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplyAdamWComputeGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(HeterogeneousRuntimeTest, ContainsFindAndSgdNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplySgdComputeGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(HeterogeneousRuntimeTest, NewContainsFindAndSgdNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildNewApplySgdComputeGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(HeterogeneousRuntimeTest, ContainsFindAndRmspropNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplyRmspropComputeGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainsAdamAndLrNodes_Success) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplyAdamAndLrComputeGraph(true);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_EQ(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainsFindAndAdamNodes_Failed) {
  setenv("ESCLUSTER_CONFIG_PATH", "st_run_data", 1);
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  EXPECT_NE(ps_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  auto fn_ps = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::PsProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("PS", ps_engine, fn_ps), SUCCESS);

  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  auto g1 = BuildApplyAdamComputeGraph(false, false, false);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  options[OPTION_EXEC_CLUSTER_SPEC] = AscendString(cluster_spec_str.c_str());
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ASSERT_NE(ret, SUCCESS);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(HeterogeneousRuntimeTest, ContainLookupNodeModelInit_Success) {
  auto ge_dev = GeRunningEnvFaker();
  FakeEmbeddingEngine(ge_dev);
  ComputeGraphPtr root_graph = BuildRemoteLookupComputeGraph();

  // Build HcclTaskDef.
  std::shared_ptr<domi::ModelTaskDef> task = MakeShared<domi::ModelTaskDef>();
  domi::TaskDef *task_def = task->add_task();
  task_def->set_type(RT_MODEL_TASK_HCCL);
  domi::KernelHcclDef *kernel_hccl_def = task_def->mutable_kernel_hccl();
  kernel_hccl_def->set_op_index(1);
  kernel_hccl_def->set_hccl_type(HCOMREMOTELOOKUP);
  kernel_hccl_def->add_input_zero_copy_flag(1);
  kernel_hccl_def->add_input_zero_copy_flag(1);
  kernel_hccl_def->add_output_zero_copy_flag(1);

  // Build GeModel.
  DavinciModel model(0, nullptr);
  GeModelPtr ge_model = std::make_shared<GeModel>();
  ge_model->SetName(root_graph->GetName());
  ge_model->SetModelTaskDef(task);
  ge_model->SetGraph(root_graph);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 10240);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_VAR_SIZE, 5120);

  // Test for Init.
  MemManager::Instance().Initialize({ RT_MEMORY_HBM, RT_MEMORY_P2P_DDR });
  model.Assign(ge_model);
  ASSERT_EQ(model.Init(), SUCCESS);
  ge_dev.Reset();
  ge_dev.InstallDefault();
  ge::MemManager::Instance().Finalize();
}

TEST_F(HeterogeneousRuntimeTest, ContainsExportNode_Success) {
  auto graph = BuildEmbeddingSaveGraph();
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMBROADCAST), nullptr);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 11);
  EXPECT_EQ(graph->GetDirectNodesSize(), 11);
}

TEST_F(HeterogeneousRuntimeTest, EmbeddingRestoreNode_Success) {
  auto graph = BuildEmbeddingRestoreGraph();
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMBROADCAST), nullptr);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 10);
  EXPECT_EQ(graph->GetDirectNodesSize(), 10);
}

TEST_F(HeterogeneousRuntimeTest, ContainsEvictNode_Success) {
  auto graph = BuildEmbeddingEvictGraph();
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMBROADCAST), nullptr);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 9);
  EXPECT_EQ(graph->GetDirectNodesSize(), 9);
}

TEST_F(HeterogeneousRuntimeTest, TestDeployDynamicSchedModelNoTiling) {
  RuntimeStub::SetInstance(std::make_shared<MockRuntime>());
  mock_handle = (void *) 0xffffffff;
  mock_method = (void *) &InitializeHeterogeneousRuntime;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);

  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto add_1 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto add_2 = OP_CFG(ADD).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data1 = OP_CFG(DATA).Attr(ATTR_NAME_OP_NO_TILING, true);
  auto data2 = OP_CFG(DATA);
  auto data3 = OP_CFG(DATA);
  DEF_GRAPH(g1) {
    CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add_1)->EDGE(0, 0)->NODE("add_2", add_2));
    CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add_1));
    CHAIN(NODE("data_3", data3)->EDGE(0, 1)->NODE("add_2", add_2));
    CHAIN(NODE("add_2", add_2)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
  };

  const auto SetUnknownOpKernelForNoTiling = [](const ComputeGraph::Vistor<NodePtr> &all_nodes) {
    GeTensorDesc tensor0(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor0_range;
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(1, 1));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0_range.push_back(std::make_pair(224, 224));
    tensor0.SetShapeRange(tensor0_range);
    TensorUtils::SetSize(tensor0, 501760);
    AttrUtils::SetBool(tensor0, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor0, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 0);
    std::vector<int64_t> max_shape_list = {1, 10, 224, 224};
    AttrUtils::SetListInt(tensor0, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    GeTensorDesc tensor1(GeShape({1, -1, 224, 224}), FORMAT_NCHW, DT_INT64);
    std::vector<std::pair<int64_t, int64_t>> tensor1_range;
    tensor1_range.push_back(std::make_pair(1, 1));
    tensor1_range.push_back(std::make_pair(1, 10));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1_range.push_back(std::make_pair(224, 224));
    tensor1.SetShapeRange(tensor1_range);
    TensorUtils::SetSize(tensor1, 501760);
    AttrUtils::SetBool(tensor1, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
    AttrUtils::SetInt(tensor1, ATTR_NAME_TENSOR_DESC_MEM_OFFSET, 1024);
    AttrUtils::SetListInt(tensor1, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);

    for (const auto &node : all_nodes) {
      const auto op_desc = node->GetOpDesc();
      if (op_desc->GetType() == DATA) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateOutputDesc(0, tensor0);
        op_desc->SetOutputOffset({2048});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
      } else if (op_desc->GetType() == ADD) {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor0);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2048});
        op_desc->SetOutputOffset({2112});
        op_desc->SetWorkspace({});
        op_desc->SetWorkspaceBytes({});
        vector<std::string> tiling_inline;
        vector<std::string> export_shape;
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        tiling_inline.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_TILING_INLINE_ENGINE, tiling_inline);
        AttrUtils::GetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
        export_shape.push_back("AIcoreEngine");
        AttrUtils::SetListStr(op_desc, ATTR_NAME_OP_EXPORT_SHAPE_ENGINE, export_shape);
      } else {
        op_desc->SetOpKernelLibName("AiCoreLib");
        op_desc->SetOpEngineName("AIcoreEngine");
        op_desc->UpdateInputDesc(0, tensor1);
        op_desc->UpdateOutputDesc(0, tensor1);
        op_desc->SetInputOffset({2112});
        op_desc->SetSrcName( { "add" } );
        op_desc->SetSrcIndex({ 0 });
      }
    }
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_NE(compute_graph, nullptr);
  SetUnknownOpKernelForNoTiling(compute_graph->GetDirectNode());
  (void)AttrUtils::SetBool(compute_graph, "dynamic_schedule_enable", true);

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  Shape shape({1, 1, 224, 224});
  TensorDesc tensor_desc(shape, FORMAT_NCHW, DT_FLOAT);
  std::vector<Tensor> input_tensors;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> data(224 * 224 * sizeof(float));
    Tensor tensor(tensor_desc, data);
    input_tensors.emplace_back(tensor);
  }

  auto runtime = (ExecutionRuntimeMock *)ExecutionRuntime::GetInstance();
  EXPECT_CALL(runtime->exchange_service_, Dequeue).WillRepeatedly(testing::Invoke(DequeueNoTilingStub));

  std::vector<Tensor> output_tensors;
  ret = session.RunGraph(1, input_tensors, output_tensors);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(output_tensors.size(), 1);
  DataFlowInfo data_flow_info;
  ret = session.FeedDataFlowGraph(1, input_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  std::vector<Tensor> fetch_output_tensors;
  ret = session.FetchDataFlowGraph(1, fetch_output_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(fetch_output_tensors.size(), 1);

  // feed empty data with eos
  data_flow_info.SetFlowFlags(1U);
  ret = session.FeedDataFlowGraph(1, {}, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  fetch_output_tensors.clear();
  ret = session.FetchDataFlowGraph(1, fetch_output_tensors, data_flow_info, 100);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_EQ(fetch_output_tensors.size(), 1);

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  auto callback = [&](Status status, std::vector<ge::Tensor> &outputs) {
    std::unique_lock<std::mutex> lk(mu);
    done = true;
    ret = status;
    cv.notify_all();
  };
  session.RunGraphAsync(1, input_tensors, callback);
  std::unique_lock<std::mutex> lk(mu);
  cv.wait_for(lk, std::chrono::seconds(5), [&]() {
    return done;
  });
  ASSERT_EQ(ret, SUCCESS);
}
}  // namespace ge
