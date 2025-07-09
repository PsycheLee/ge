/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "ge_graph_dsl/graph_dsl.h"
#include "init/gelib.h"
#include "macro_utils/dt_public_scope.h"
#include "dflow/compiler/passes/embedding_service_pass.h"
#include "macro_utils/dt_public_unscope.h"

using namespace testing;

namespace ge {
class EmbeddingServicePassTest : public testing::Test {
 protected:
  void SetUp() {
    ge::EmbeddingServicePassManager::GetInstance().SetExecuteTimes(2);
  }
  void TearDown() {
    ge::EmbeddingServicePassManager::GetInstance().SetExecuteTimes(-1);
  }
};

namespace {
const std::string FAKE_REMOTE_LOOKUP_UNIQUED = "FakeRemoteLookupUniqued";
// simulate setting list attr for ES op in TFA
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
      for (auto it : opt_attr_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
    } else if ((node->GetType() == EMBEDDING_TABLE_FIND_AND_INIT) || (node->GetType() == FAKE_REMOTE_LOOKUP_UNIQUED)) {
      for (auto it : lookup_attr_int_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
      for (auto it : lookup_attr_float_map) {
        (void)AttrUtils::SetListFloat(node->GetOpDesc(), it.first, it.second);
      }
      for (auto it : lookup_attr_str_map) {
        (void)AttrUtils::SetListStr(node->GetOpDesc(), it.first, it.second);
      }
    } else if (node->GetType() == EMBEDDING_APPLY_ADAM_W) {
      for (auto it : adamw_attr_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
    } else if (node->GetType() == EMBEDDING_TABLE_FIND) {
      for (auto it : infer_lookup_attr_int_map) {
        (void)AttrUtils::SetListInt(node->GetOpDesc(), it.first, it.second);
      }
      for (auto it : infer_lookup_attr_float_map) {
        (void)AttrUtils::SetListFloat(node->GetOpDesc(), it.first, it.second);
      }
    }
  }
  return SUCCESS;
}

static ComputeGraphPtr BuildEmbeddingFindComputeGraph(bool is_infer) {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);

  DEF_GRAPH(root_graph_def) {
    const auto cast = OP_CFG(CAST).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_UINT64, {1});
    const auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto lookup = OP_CFG(EMBEDDING_TABLE_FIND)
                      .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                      .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                      .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                      .Attr(ATTR_NAME_EXECUTE_TIMES, 2)
                      .InCnt(2)
                      .OutCnt(1);
    if (!is_infer) {
      lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT)
                   .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                   .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                   .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                   .Attr(ATTR_NAME_EXECUTE_TIMES, 2)
                   .InCnt(2)
                   .OutCnt(1);
    }
    const auto fake_op = OP_CFG("FakeOpNpu")
                             .InCnt(1)
                             .OutCnt(1)
                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
                             .TensorDesc(FORMAT_ND, DT_INT32, {16});
    CHAIN(NODE("table_id", const_op)->EDGE(0, 0)->
          NODE("lookup", lookup)->EDGE(0, 0)->
          NODE("fp", fake_op)->EDGE(0, 0)->
          NODE("node_output", NETOUTPUT)
    );
    CHAIN(NODE("keys", data)->EDGE(0, 1)->NODE("keys_cast", cast)->EDGE(0, 1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildEmbeddingHostUniqFindComputeGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);

  DEF_GRAPH(root_graph_def) {
    const auto cast = OP_CFG(CAST).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_UINT64, {1});
    const auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto lookup = OP_CFG(FAKE_REMOTE_LOOKUP_UNIQUED)
                      .InCnt(2)
                      .OutCnt(1)
                      .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                      .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                      .Attr(ATTR_NAME_EXECUTE_TIMES, 2)
                      .Attr(ATTR_NAME_EMBEDDING_DIM, 4);
    const auto fake_op = OP_CFG("FakeOpNpu")
                             .InCnt(1)
                             .OutCnt(1)
                             .TensorDesc(FORMAT_ND, DT_INT32, {16})
                             .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU");
    CHAIN(NODE("table_id", const_op)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->
          NODE("fp", fake_op)->EDGE(0, 0)->NODE("node_output", NETOUTPUT));
    CHAIN(NODE("keys", data)->EDGE(0, 1)->NODE("keys_cast", cast)->EDGE(0, 1)->NODE("lookup", lookup));
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildEmbeddingSaveGraph() {
  uint32_t value = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_UINT32);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint32_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);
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
                                  .Attr(ATTR_NAME_TAG_ID, 0)
                                  .Attr("_padding_key", 1)
                                  .Attr("_embedding_flags", 1)
                                  .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
      const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1).Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                              .Attr(ATTR_NAME_EMBEDDING_DIM, 4).Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                              .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").Attr(ATTR_NAME_EXECUTE_TIMES, 1);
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
      CHAIN(NODE("global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));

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
      const auto lookup1 = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1).Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                .Attr(ATTR_NAME_EMBEDDING_DIM, 4).Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                                .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").Attr(ATTR_NAME_EXECUTE_TIMES, 1);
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
      CHAIN(NODE("global_step1", global_step1)->EDGE(0, 9)->NODE("adam1", apply_adam1));

      CHAIN(NODE("table_id4", table_id4)->EDGE(0, 0)->NODE("lookup1", lookup1)->EDGE(0, 0)->NODE("grad1", grad1));
      CHAIN(NODE("keys1", keys1)->EDGE(0, 1)->NODE("lookup1", lookup1));
    };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdamComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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

    const auto keys2 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1);
    const auto feature_map = OP_CFG(EMBEDDING_FEATURE_MAPPING_V2).InCnt(1).OutCnt(1);
    const auto feature_map_insert = OP_CFG(EMBEDDING_FEATURE_MAPPING_INSERT).InCnt(1).OutCnt(1);
    const auto apply_adam = OP_CFG(EMBEDDING_APPLY_ADAM)
                                .InCnt(9)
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
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 9);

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
    CHAIN(NODE("keys", keys)->EDGE(0, 8)->NODE("adam", apply_adam));
    CHAIN(NODE("global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));

    CHAIN(NODE("key2", keys2)->EDGE(0, 0)->NODE("fm", feature_map)->EDGE(0, 0)->
          NODE("fm_insert", feature_map_insert)->CTRL_EDGE()->NODE("node_output", NETOUTPUT));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdamWComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
      if (is_ok_graph) {
        CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
              NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
              NODE("adam_w", apply_adam_w)->CTRL_EDGE()->
              NODE("node_output", NETOUTPUT));
      } else {
        CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
              NODE("adam_w", apply_adam_w)->CTRL_EDGE()->
              NODE("node_output", NETOUTPUT));
      }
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
      CHAIN(NODE("global_step", global_step)->EDGE(0, 11)->NODE("adam_w", apply_adam_w));
      if (is_contains_lookup) {
        CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
        CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
      }
    };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildFakeFindAndAdamComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
  const auto float_const_op = OP_CFG(CONSTANTOP).OutCnt(1).Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
      .Weight(float_const_tensor);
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
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {})
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto keys = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    const auto gather = OP_CFG("FakeOpNpu1").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    const auto apply_adam = OP_CFG(EMBEDDING_APPLY_ADAM)
                                .InCnt(9)
                                .OutCnt(1)
                                .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                .Attr(ATTR_NAME_EXECUTE_TIMES, 2)
                                .Attr(ATTR_NAME_TAG_ID, 0)
                                .Attr("_padding_key", 1)
                                .Attr("_embedding_flags", 1)
                                .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(FAKE_REMOTE_LOOKUP_UNIQUED)
                            .InCnt(2)
                            .OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 20)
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
    CHAIN(NODE("global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdamAndLrComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
                                .Attr(ATTR_NAME_EXECUTE_TIMES, 2)
                                .Attr(ATTR_NAME_TAG_ID, 0)
                                .Attr("_padding_key", 1)
                                .Attr("_embedding_flags", 1)
                                .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                            .Attr(ATTR_NAME_EXECUTE_TIMES, 2);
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
    CHAIN(NODE("global_step", global_step)->EDGE(0, 9)->NODE("adam", apply_adam));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyAdaGradComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
                                    .Attr(ATTR_NAME_TAG_ID, 0)
                                    .Attr("_padding_key", 1)
                                    .Attr("_embedding_flags", 1)
                                    .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("ada_grad", apply_ada_grad)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("ada_grad", apply_ada_grad)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    }

    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("grad", grad)->EDGE(0, 2)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("keys", keys)->EDGE(0, 3)->NODE("ada_grad", apply_ada_grad));
    CHAIN(NODE("global_step", global_step)->EDGE(0, 4)->NODE("ada_grad", apply_ada_grad));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplySgdComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
    const auto apply_sgd = OP_CFG(EMBEDDING_APPLY_SGD).InCnt(4).OutCnt(1)
                               .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                               .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                               .Attr(ATTR_NAME_TAG_ID, 0)
                               .Attr("_padding_key", 1)
                               .Attr("_embedding_flags", 1)
                               .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("apply_sgd", apply_sgd)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("apply_sgd", apply_sgd)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    }
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("grad", grad)->EDGE(0, 2)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("keys", keys)->EDGE(0, 3)->NODE("apply_sgd", apply_sgd));
    CHAIN(NODE("global_step", global_step)->EDGE(0, 4)->NODE("apply_sgd", apply_sgd));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyRmspropComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
    const auto apply_rmsprop = OP_CFG(EMBEDDING_APPLY_RMSPROP).InCnt(7).OutCnt(1)
                                   .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                                   .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                   .Attr(ATTR_NAME_TAG_ID, 0)
                                   .Attr("_padding_key", 1)
                                   .Attr("_embedding_flags", 1)
                                   .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
                            .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
                            .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                            .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
            NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("rmsprop", apply_rmsprop)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
            NODE("rmsprop", apply_rmsprop)->CTRL_EDGE()->
            NODE("node_output", NETOUTPUT));
    }
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("rho", float_const_op)->EDGE(0, 2)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("momentum", float_const_op)->EDGE(0, 3)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("epsilon", float_const_op)->EDGE(0, 4)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("grad", grad)->EDGE(0, 5)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("keys", keys)->EDGE(0, 6)->NODE("rmsprop", apply_rmsprop));
    CHAIN(NODE("global_step", global_step)->EDGE(0, 7)->NODE("rmsprop", apply_rmsprop));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

static ComputeGraphPtr BuildApplyFtrlComputeGraph(bool is_contains_lookup, bool is_ok_graph) {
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
    const auto apply_ftrl = OP_CFG(EMBEDDING_APPLY_FTRL).InCnt(7).OutCnt(1)
        .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
        .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
        .Attr(ATTR_NAME_TAG_ID, 0)
        .Attr("_padding_key", 1)
        .Attr("_embedding_flags", 1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto lookup = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(2).OutCnt(1)
        .Attr(ATTR_NAME_MAX_KEY_NUM, 100)
        .Attr(ATTR_NAME_EMBEDDING_DIM, 4)
        .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    const auto grad = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
    if (is_ok_graph) {
      CHAIN(NODE("table_id1", table_id1)->EDGE(0, 0)->
          NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
          NODE("apply_ftrl", apply_ftrl)->CTRL_EDGE()->
          NODE("node_output", NETOUTPUT));
    } else {
      CHAIN(NODE("table_to_resource", table_to_res)->EDGE(0, 0)->
          NODE("apply_ftrl", apply_ftrl)->CTRL_EDGE()->
          NODE("node_output", NETOUTPUT));
    }
    CHAIN(NODE("lr", float_const_op)->EDGE(0, 1)->NODE("apply_ftrl", apply_ftrl));
    CHAIN(NODE("lr_power", float_const_op)->EDGE(0, 2)->NODE("apply_ftrl", apply_ftrl));
    CHAIN(NODE("lambda1", float_const_op)->EDGE(0, 3)->NODE("apply_ftrl", apply_ftrl));
    CHAIN(NODE("lambda2", float_const_op)->EDGE(0, 4)->NODE("apply_ftrl", apply_ftrl));
    CHAIN(NODE("grad", grad)->EDGE(0, 5)->NODE("apply_ftrl", apply_ftrl));
    CHAIN(NODE("keys", keys)->EDGE(0, 6)->NODE("apply_ftrl", apply_ftrl));
    CHAIN(NODE("global_step", global_step)->EDGE(0, 7)->NODE("apply_ftrl", apply_ftrl));
    if (is_contains_lookup) {
      CHAIN(NODE("table_id2", table_id2)->EDGE(0, 0)->NODE("lookup", lookup)->EDGE(0, 0)->NODE("grad", grad));
      CHAIN(NODE("keys", keys)->EDGE(0, 1)->NODE("lookup", lookup));
    }
  };
  auto root_graph = ToComputeGraph(root_graph_def);
  (void)SetNodeListAttr(root_graph);
  return root_graph;
}

} // namespace
// test infer op
TEST_F(EmbeddingServicePassTest, EmbeddingLookup_Success) {
  setenv("RANK_SIZE", "1", 1);
  auto graph = BuildEmbeddingFindComputeGraph(true);
  EmbeddingServicePass lookup_pass;
  EXPECT_EQ(lookup_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMREMOTELOOKUP), nullptr);
  unsetenv("RANK_SIZE");
}

// test host unique op
TEST_F(EmbeddingServicePassTest, ContainsFindUniqueNode_Success) {
  auto graph = BuildEmbeddingHostUniqFindComputeGraph();
  EmbeddingServicePass lookup_pass;
  EXPECT_EQ(lookup_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTELOOKUPUNIQUEDANDPAIRED), nullptr);
}

// test adam optimizer
TEST_F(EmbeddingServicePassTest, ContainsFindUniqueNode_MultiRank_Success) {
  setenv("RANK_SIZE", "8", 1);
  setenv("RANK_ID", "0", 1);
  auto graph = BuildEmbeddingHostUniqFindComputeGraph();
  EmbeddingServicePass lookup_pass;
  EXPECT_EQ(lookup_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTELOOKUPUNIQUEDANDPAIRED), nullptr);
  unsetenv("RANK_SIZE");
  unsetenv("RANK_ID");
}

// test train op
TEST_F(EmbeddingServicePassTest, ContainsFindNode_Success) {
  auto graph = BuildEmbeddingFindComputeGraph(false);
  EmbeddingServicePass lookup_pass;
  EXPECT_EQ(lookup_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTELOOKUPPAIRED), nullptr);
}

// test adam optimizer
TEST_F(EmbeddingServicePassTest, ContainsApplyAdamNode_MultiRank_Success) {
  setenv("RANK_SIZE", "8", 1);
  setenv("RANK_ID", "0", 1);
  auto graph = BuildApplyAdamComputeGraph(false, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
  unsetenv("RANK_SIZE");
  unsetenv("RANK_ID");
}

// test adam optimizer
TEST_F(EmbeddingServicePassTest, ContainsApplyAdamNode_SingleRank_Success) {
  setenv("RANK_SIZE", "1", 1);
  setenv("RANK_ID", "0", 1);
  auto graph = BuildApplyAdamComputeGraph(false, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
  unsetenv("RANK_SIZE");
  unsetenv("RANK_ID");
}

// test adam optimizer and exponential decay lr
TEST_F(EmbeddingServicePassTest, ContainsAdamAndLrNode_Success) {
  auto graph = BuildApplyAdamAndLrComputeGraph(false, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

// test sgd optimizer
TEST_F(EmbeddingServicePassTest, ContainsApplySgdNode_Success) {
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 0);
  auto graph = BuildApplySgdComputeGraph(false, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 0);
}

// test rmsprop optimizer
TEST_F(EmbeddingServicePassTest, ContainsApplyRmspropNode_Success) {
  auto graph = BuildApplyRmspropComputeGraph(false, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

// test ftrl optimizer
TEST_F(EmbeddingServicePassTest, ContainsApplyFtrlNode_Success) {
  auto graph = BuildApplyFtrlComputeGraph(false, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

TEST_F(EmbeddingServicePassTest, ContainsFindAndApplyAdamNodes_Success) {
  auto graph = BuildApplyAdamComputeGraph(true, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

TEST_F(EmbeddingServicePassTest, ContainsFindAndApplyAdamWNodes_Success) {
  auto graph = BuildApplyAdamWComputeGraph(true, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

TEST_F(EmbeddingServicePassTest, ContainsFindAndTwoApplyAdamNodes_Success) {
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 0);
  auto graph = BuildTwoApplyAdamComputeGraph(false);
  auto graph1 = BuildTwoApplyAdamComputeGraph(true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
  EXPECT_EQ(embedding_service_pass.Run(graph1), FAILED);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 0);
}

TEST_F(EmbeddingServicePassTest, ContainsFakeFindAndApplyAdamNodes_Success) {
  auto graph = BuildFakeFindAndAdamComputeGraph(true, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

// 8 devices, rank 0
TEST_F(EmbeddingServicePassTest, ContainsFakeFindAndApplyAdamNodes_MultiRank_Success) {
  setenv("RANK_SIZE", "8", 1);
  setenv("RANK_ID", "0", 1);
  auto graph = BuildFakeFindAndAdamComputeGraph(true, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
  unsetenv("RANK_SIZE");
  unsetenv("RANK_ID");
}

TEST_F(EmbeddingServicePassTest, ContainsFindAndApplyAdaGradNodes_Success) {
  auto graph = BuildApplyAdaGradComputeGraph(true, true);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMCOLLREMOTEUPDATEPAIRED), nullptr);
}

TEST_F(EmbeddingServicePassTest, ContainsAbnormalAdamInputNode_Failed) {
  auto graph = BuildApplyAdamComputeGraph(false, false);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_NE(embedding_service_pass.Run(graph), SUCCESS);
}

TEST_F(EmbeddingServicePassTest, ContainsAbnormalGradInputNode_Failed) {
  auto graph = BuildApplyAdaGradComputeGraph(false, false);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_NE(embedding_service_pass.Run(graph), SUCCESS);
}

TEST_F(EmbeddingServicePassTest, EmbeddingSave_Success) {
  auto graph = BuildEmbeddingSaveGraph();
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_SIZE", "1", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  NodePtr broadcast_node = graph->FindFirstNodeMatchType(HCOMBROADCAST);
  EXPECT_NE(broadcast_node, nullptr);
  EXPECT_EQ(broadcast_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 11);
  EXPECT_EQ(graph->GetDirectNodesSize(), 11);
  NodePtr export_node = graph->FindFirstNodeMatchType(EMBEDDING_TABLE_EXPORT);
  EXPECT_NE(export_node, nullptr);
  EXPECT_EQ(export_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  EXPECT_EQ(export_node->GetInDataAnchor(3)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  NodePtr var_export_node = graph->FindFirstNodeMatchType(EMBEDDING_COMPUTE_VAR_EXPORT);
  EXPECT_EQ(export_node->GetInDataAnchor(3)->GetPeerOutAnchor()->GetOwnerNode(),
            var_export_node->GetInDataAnchor(3)->GetPeerOutAnchor()->GetOwnerNode());
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  unsetenv("RANK_SIZE");
}

TEST_F(EmbeddingServicePassTest, EmbeddingRestore_Success) {
  auto graph = BuildEmbeddingRestoreGraph();
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_SIZE", "1", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  NodePtr broadcast_node = graph->FindFirstNodeMatchType(HCOMBROADCAST);
  EXPECT_NE(broadcast_node, nullptr);
  EXPECT_EQ(broadcast_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 10);
  EXPECT_EQ(graph->GetDirectNodesSize(), 10);
  NodePtr import_node = graph->FindFirstNodeMatchType(EMBEDDING_TABLE_IMPORT);
  EXPECT_NE(import_node, nullptr);
  EXPECT_EQ(import_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  EXPECT_EQ(import_node->GetInDataAnchor(3)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  unsetenv("RANK_SIZE");
}

TEST_F(EmbeddingServicePassTest, EmbeddingEvict_Rank0Success) {
  auto graph = BuildEmbeddingEvictGraph();
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_SIZE", "2", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMBROADCAST), nullptr);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 11);
  EXPECT_EQ(graph->GetDirectNodesSize(), 11);
  NodePtr evict_node = graph->FindFirstNodeMatchType(EMBEDDING_TABLE_EVICT);
  EXPECT_NE(evict_node, nullptr);
  EXPECT_EQ(evict_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  unsetenv("RANK_ID");
}

TEST_F(EmbeddingServicePassTest, EmbeddingEvict_NonRank0Success) {
  auto graph = BuildEmbeddingEvictGraph();
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "1";
  setenv("RANK_SIZE", "2", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  NodePtr evict_node = graph->FindFirstNodeMatchType(EMBEDDING_TABLE_EVICT);
  EXPECT_NE(evict_node, nullptr);
  EXPECT_EQ(evict_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  unsetenv("RANK_ID");
}

TEST_F(EmbeddingServicePassTest, EmbeddingEvict_SingleRankSuccess) {
  auto graph = BuildEmbeddingEvictGraph();
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_SIZE", "1", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EmbeddingServicePass embedding_service_pass;
  EXPECT_EQ(embedding_service_pass.Run(graph), SUCCESS);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMBROADCAST), nullptr);
  EXPECT_NE(graph->FindFirstNodeMatchType(HCOMGATHER), nullptr);
  EXPECT_EQ(graph->GetAllNodesSize(), 9);
  EXPECT_EQ(graph->GetDirectNodesSize(), 9);
  NodePtr evict_node = graph->FindFirstNodeMatchType(EMBEDDING_TABLE_EVICT);
  EXPECT_NE(evict_node, nullptr);
  EXPECT_EQ(evict_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetType(), DATA);
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  unsetenv("RANK_ID");
}

} // namespace ge
