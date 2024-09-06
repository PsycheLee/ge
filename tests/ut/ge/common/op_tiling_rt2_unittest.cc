/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "graph/ge_tensor.h"
#include "graph/compute_graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/anchor_utils.h"
#include "op_tiling/op_tiling_utils.h"
#include "op_tiling/op_tiling_constants.h"
#include "op_tiling/op_compile_info_manager.h"
#include "common/op_tiling/op_tiling_rt2.h"

#include "register/op_impl_registry.h"
#include "register/op_impl_registry_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "exe_graph/runtime/atomic_clean_tiling_context.h"
#include "common/share_graph.h"

#include "common/sgt_slice_type.h"
#include "faker/space_registry_faker.h"

using namespace std;
using namespace ge;
using namespace gert;

namespace optiling {
namespace {
static string parse_int(const std::stringstream& tiling_data) {
  auto data = tiling_data.str();
  string result;
  int64_t tmp = 0;
  for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
    memcpy(&tmp, data.c_str() + i, sizeof(tmp));
    result += std::to_string(tmp);
    result += " ";
  }

  return result;
}
}
class CompileInfoJson : public CompileInfoBase {
public:
  CompileInfoJson(const std::string &json) : json_str_(json) {}
  ~CompileInfoJson() {}
private:
  std::string json_str_;
};

class RegisterOpTilingRT2UT : public testing::Test {
protected:
  void SetUp() {}

  void TearDown() {}
};
uint32_t tiling_parse_count = 0;
struct DummyTilingParams {
  int64_t x;
  int64_t y;
};
struct DummyCompileInfo {
  int64_t tiling_key;
  int64_t block_dim;
  bool is_need_atomic;
  int64_t tiling_cond;
  std::vector<int64_t> c;
};
struct DynamicAtomicAddrCleanCompileInfo : public optiling::CompileInfoBase {
  uint32_t workspace_num = 0;
  uint32_t core_num = 0;
  uint32_t ub_size = 0;
  std::vector<int64_t> _workspace_index_list;
};
struct DynamicAtomicAddrCleanParam {
  uint32_t workspace_num = 0;
  uint32_t core_num = 0;
  uint32_t ub_size = 0;
  std::vector<int64_t> clean_workspace_size;  // write input to tiling data
  std::vector<int64_t> clean_output_size; // write input to tiling data
};
ge::graphStatus DummyTiling(TilingContext *tiling_context) {
  auto compile_info = reinterpret_cast<const DummyCompileInfo *>(tiling_context->GetCompileInfo());
  // simulate op write tiling info
  tiling_context->SetTilingKey(compile_info->tiling_key);
  tiling_context->SetBlockDim(compile_info->block_dim);
  tiling_context->SetNeedAtomic(compile_info->is_need_atomic);
  tiling_context->SetTilingCond(compile_info->tiling_cond);
  // write tiling data
  DummyTilingParams *tiling_data_ptr = tiling_context->GetTilingData<DummyTilingParams>();
  EXPECT_NE(tiling_data_ptr, nullptr);
  tiling_data_ptr->x = 1;
  tiling_data_ptr->y = 2;

  // write workspace {0,1,2}
  for (size_t i = 0U; i < 3; ++i) {
    size_t *workspace_size = tiling_context->GetWorkspaceSizes(i + 1);
    *(workspace_size + i) = i;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DummyTilingParse(TilingParseContext *tiling_parse_context) {
  tiling_parse_count++;
  auto compile_info = tiling_parse_context->GetCompiledInfo<DummyCompileInfo>();
  compile_info->tiling_key = 123;
  compile_info->block_dim = 456;
  compile_info->is_need_atomic = true;
  compile_info->tiling_cond = 789;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(ConcatV2).TilingParse<DummyCompileInfo>(DummyTilingParse).Tiling(DummyTiling);

// 把输入的compile info写入out workspace，用于外部校验vn
ge::graphStatus DummyTilingForDynamicAtomicAddrClean(TilingContext *context) {
  auto compute_node_info = context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto compile_info = reinterpret_cast<const DynamicAtomicAddrCleanCompileInfo *>(context->GetCompileInfo());
  if (compile_info == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const std::vector<int64_t> &workspace_idx = compile_info->_workspace_index_list;

  size_t clean_tensor_num = compute_node_info->GetInputsNum() - 1;

  TilingData *tiling_data = context->GetRawTilingData();
  if (tiling_data == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "op: tiling_data nullptr!");
    return ge::GRAPH_FAILED;
  }

  auto atomic_clean_context = reinterpret_cast<AtomicCleanTilingContext *>(context);
   // write workspace 
  size_t *workspace_size = context->GetWorkspaceSizes(6);
  *workspace_size = compile_info->core_num;
  *(workspace_size + 1) = compile_info->ub_size;
  *(workspace_size + 2) = compile_info->workspace_num;
  *(workspace_size + 3) = workspace_idx[0];

  size_t idx = 0U;
  for (; idx < clean_tensor_num; ++idx) {
    auto tensor_size = atomic_clean_context->GetCleanOutputSize(idx);
    *(workspace_size + 4 + idx) = tensor_size;
  }

  if (!workspace_idx.empty()) {
    auto ws_sizes = atomic_clean_context->GetCleanWorkspaceSizes();
    if (ws_sizes == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "op: ws_size nullptr!");
      return ge::GRAPH_FAILED;
    }
    if (ws_sizes->GetSize() == 0U) {
      GELOGE(ge::GRAPH_FAILED, "Clean workspace size is 0!");
      return ge::GRAPH_FAILED;
    }
    auto ws_size_data = reinterpret_cast<const uint64_t *>(ws_sizes->GetData());
    for (size_t i = 0U; i < workspace_idx.size(); ++i, ++idx) {
      auto tensor_size = ws_size_data[workspace_idx[i]];
      *(workspace_size + 4 + idx) = tensor_size;
    }
  }
  return ge::GRAPH_SUCCESS;
}

// 校验同一个compile info进来， tiling parse的缓存功能
TEST_F(RegisterOpTilingRT2UT, AicoreParseAndTilingSuccessTwice) {
  tiling_parse_count = 0U;
  SpaceRegistryFaker::UpdateOpImplToDefaultSpaceRegistry();
  auto graph = ShareGraph::ConcatV2ConstDependencyGraph();
  auto concatv2_node = graph->FindNode("concatv2");
  (void)ge::AttrUtils::SetStr(concatv2_node->GetOpDesc(), COMPILE_INFO_JSON, "testst");
  utils::OpRunInfo run_info;
  auto op = ge::OpDescUtils::CreateOperatorFromNode(concatv2_node);
  fe::PlatFormInfos platform_infos;
  graphStatus ret = AicoreRtParseAndTiling(op, platform_infos, run_info);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(tiling_parse_count, 1U);

  // check tiling output
  EXPECT_EQ(run_info.GetTilingKey(), 123);
  EXPECT_EQ(run_info.GetBlockDim(), 456);
  EXPECT_EQ(run_info.GetClearAtomic(), true);
  EXPECT_EQ(run_info.GetTilingCond(), 789);
  std::string tiling_data_str = parse_int(run_info.GetAllTilingData());
  EXPECT_EQ(tiling_data_str, "1 2 ");
  auto workspace = run_info.GetAllWorkspaces();
  EXPECT_EQ(run_info.GetWorkspaceNum(), 3);
  EXPECT_EQ(workspace[0], 0);
  EXPECT_EQ(workspace[1], 1);
  EXPECT_EQ(workspace[2], 2);

  utils::OpRunInfo run_info2;
  ret = AicoreRtParseAndTiling(op, platform_infos, run_info2);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(tiling_parse_count, 1U);
   // check tiling output
  EXPECT_EQ(run_info2.GetTilingKey(), 123);
  EXPECT_EQ(run_info2.GetBlockDim(), 456);
  EXPECT_EQ(run_info2.GetClearAtomic(), true);
  EXPECT_EQ(run_info2.GetTilingCond(), 789);
  tiling_data_str = parse_int(run_info2.GetAllTilingData());
  EXPECT_EQ(tiling_data_str, "1 2 ");
  workspace = run_info2.GetAllWorkspaces();
  EXPECT_EQ(run_info2.GetWorkspaceNum(), 3);
  EXPECT_EQ(workspace[0], 0);
  EXPECT_EQ(workspace[1], 1);
  EXPECT_EQ(workspace[2], 2);
}

// 校验compile info json null, no cache
TEST_F(RegisterOpTilingRT2UT, AicoreParseAndTilingSuccessTwiceWithEmptyTiling) {
  tiling_parse_count = 0U;
  SpaceRegistryFaker::UpdateOpImplToDefaultSpaceRegistry();
  auto graph = ShareGraph::ConcatV2ConstDependencyGraph();
  auto concatv2_node = graph->FindNode("concatv2");
  (void)ge::AttrUtils::SetStr(concatv2_node->GetOpDesc(), COMPILE_INFO_JSON, "");
  utils::OpRunInfo run_info;
  auto op = ge::OpDescUtils::CreateOperatorFromNode(concatv2_node);
  fe::PlatFormInfos platform_infos;
  graphStatus ret = AicoreRtParseAndTiling(op, platform_infos, run_info);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(tiling_parse_count, 1U);

  // check tiling output
  EXPECT_EQ(run_info.GetTilingKey(), 123);
  EXPECT_EQ(run_info.GetBlockDim(), 456);
  EXPECT_EQ(run_info.GetClearAtomic(), true);
  EXPECT_EQ(run_info.GetTilingCond(), 789);
  std::string tiling_data_str = parse_int(run_info.GetAllTilingData());
  EXPECT_EQ(tiling_data_str, "1 2 ");
  auto workspace = run_info.GetAllWorkspaces();
  EXPECT_EQ(run_info.GetWorkspaceNum(), 3);
  EXPECT_EQ(workspace[0], 0);
  EXPECT_EQ(workspace[1], 1);
  EXPECT_EQ(workspace[2], 2);

  ge::AttrUtils::SetStr(concatv2_node->GetOpDesc(), COMPILE_INFO_JSON, "");
  utils::OpRunInfo run_info2;
  ret = AicoreRtParseAndTiling(op, platform_infos, run_info2);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(tiling_parse_count, 2U);
  // check tiling output
  EXPECT_EQ(run_info2.GetTilingKey(), 123);
  EXPECT_EQ(run_info2.GetBlockDim(), 456);
  EXPECT_EQ(run_info2.GetClearAtomic(), true);
  EXPECT_EQ(run_info2.GetTilingCond(), 789);
  tiling_data_str = parse_int(run_info2.GetAllTilingData());
  EXPECT_EQ(tiling_data_str, "1 2 ");
  workspace = run_info2.GetAllWorkspaces();
  EXPECT_EQ(run_info2.GetWorkspaceNum(), 3);
  EXPECT_EQ(workspace[0], 0);
  EXPECT_EQ(workspace[1], 1);
  EXPECT_EQ(workspace[2], 2);
}

TEST_F(RegisterOpTilingRT2UT, AicoreParseAndTilingSuccess) {
  SpaceRegistryFaker::UpdateOpImplToDefaultSpaceRegistry();
  auto graph = ShareGraph::ConcatV2ConstDependencyGraph();
  auto concatv2_node = graph->FindNode("concatv2");
  ge::AttrUtils::SetStr(concatv2_node->GetOpDesc(), COMPILE_INFO_JSON, "testst");
  (void)ge::AttrUtils::SetBool(concatv2_node->GetOpDesc(), "_memcheck", true);
  (void)ge::AttrUtils::SetInt(concatv2_node->GetOpDesc(), "ori_op_para_size", 24);
  utils::OpRunInfo run_info;
  auto op = ge::OpDescUtils::CreateOperatorFromNode(concatv2_node);
  fe::PlatFormInfos platform_infos;
  graphStatus ret = AicoreRtParseAndTiling(op, platform_infos, run_info);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  // check tiling output
  EXPECT_EQ(run_info.GetTilingKey(), 123);
  EXPECT_EQ(run_info.GetBlockDim(), 456);
  EXPECT_EQ(run_info.GetClearAtomic(), true);
  EXPECT_EQ(run_info.GetTilingCond(), 789);
  std::string tiling_data_str = parse_int(run_info.GetAllTilingData());
  EXPECT_EQ(tiling_data_str, "1 2 0 0 0 0 0 0 1 2 4 2 3 4 5 4 2 3 4 5 4 2 6 4 5 200 ");
  auto workspace = run_info.GetAllWorkspaces();
  EXPECT_EQ(run_info.GetWorkspaceNum(), 3);
  EXPECT_EQ(workspace[0], 0);
  EXPECT_EQ(workspace[1], 1);
  EXPECT_EQ(workspace[2], 2);
}

TEST_F(RegisterOpTilingRT2UT, AicoreParseAndTilingSuccess02) {
  SpaceRegistryFaker::UpdateOpImplToDefaultSpaceRegistry();
  auto graph = ShareGraph::ConcatV2ConstDependencyGraph();
  auto concatv2_node = graph->FindNode("concatv2");
  ge::AttrUtils::SetStr(concatv2_node->GetOpDesc(), COMPILE_INFO_JSON, "testst");
  (void)ge::AttrUtils::SetBool(concatv2_node->GetOpDesc(), "_memcheck", true);
  utils::OpRunInfo run_info;
  auto op = ge::OpDescUtils::CreateOperatorFromNode(concatv2_node);
  fe::PlatFormInfos platform_infos;
  graphStatus ret = AicoreRtParseAndTiling(op, platform_infos, run_info);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  // check tiling output
  EXPECT_EQ(run_info.GetTilingKey(), 123);
  EXPECT_EQ(run_info.GetBlockDim(), 456);
  EXPECT_EQ(run_info.GetClearAtomic(), true);
  EXPECT_EQ(run_info.GetTilingCond(), 789);
  std::string tiling_data_str = parse_int(run_info.GetAllTilingData());
  EXPECT_EQ(tiling_data_str, "1 2 0 0 0 0 0 1 2 4 2 3 4 5 4 2 3 4 5 4 2 6 4 5 192 ");
  auto workspace = run_info.GetAllWorkspaces();
  EXPECT_EQ(run_info.GetWorkspaceNum(), 3);
  EXPECT_EQ(workspace[0], 0);
  EXPECT_EQ(workspace[1], 1);
  EXPECT_EQ(workspace[2], 2);
}

TEST_F(RegisterOpTilingRT2UT, AicoreWithAtomicParseAndTilingSuccess) {
  SpaceRegistryFaker::UpdateOpImplToDefaultSpaceRegistry();
  // mock dynamic atomic clean tiling func
  OpImplRegistry::GetInstance().CreateOrGetOpImpl("trans1").tiling = DummyTilingForDynamicAtomicAddrClean;

  auto graph = ShareGraph::BuildAtomicAicoreGraph();
  auto trans1_node = graph->FindNode("trans1");
  trans1_node->GetOpDesc()->SetWorkspaceBytes({256,1,2}); // simulate trans1 node finished tiling
  (void)ge::AttrUtils::SetListInt(trans1_node->GetOpDesc(), "tbe_op_atomic_dtypes", {0});
  ge::TensorUtils::SetSize(*trans1_node->GetOpDesc()->MutableOutputDesc(0), 128);
  std::map<int64_t, int64_t> index_2_workspace_size = {{0,5}};
  std::map<string, std::map<int64_t, int64_t>> atomic_workspace_info = {{"trans1", index_2_workspace_size}};
  trans1_node->GetOpDesc()->SetExtAttr(ge::EXT_ATTR_ATOMIC_WORKSPACE_INFO, atomic_workspace_info);

  utils::OpRunInfo run_info;
  fe::PlatFormInfos platform_infos;
  auto op = ge::OpDescUtils::CreateOperatorFromNode(trans1_node);
  graphStatus ret = AtomicRtParseAndTiling(op, platform_infos, run_info);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // expect value
  std::vector<std::pair<std::string, int64_t>> expect_value = {{"core_num", 8},         {"ub_size", 131072},
                                                               {"workspace_num", 1},    {"workspace_index", 0},
                                                               {"clean_out_size", 128}, {"clean_workspace_size", 256}};
  auto workspace = run_info.GetAllWorkspaces();
  for (size_t i = 0; i < run_info.GetWorkspaceNum(); ++i) {
    EXPECT_EQ(workspace[i], expect_value[i].second);
  }
}

TEST_F(RegisterOpTilingRT2UT, AicoreWithMemsetParseAndTilingSuccess) {
  SpaceRegistryFaker::UpdateOpImplToDefaultSpaceRegistry();
  // mock dynamic atomic clean tiling func
  OpImplRegistry::GetInstance().CreateOrGetOpImpl("MemSet").tiling = DummyTilingForDynamicAtomicAddrClean;

  auto graph = ShareGraph::BuildMemSetAicoreGraph();
  auto memset_node = graph->FindNode("memset");
  memset_node->GetOpDesc()->SetWorkspaceBytes({256, 32}); // simulate trans1 node finished tiling

  utils::OpRunInfo run_info;
  fe::PlatFormInfos platform_infos;
  auto op = ge::OpDescUtils::CreateOperatorFromNode(memset_node);
  graphStatus ret = AtomicRtParseAndTiling(op, platform_infos, run_info);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(RegisterOpTilingRT2UT, FftsRtParseAndTilingSuccess) {
  auto graph = ShareGraph::ConcatV2ConstDependencyGraph();
  auto node = graph->FindNode("concatv2");
  const auto &op_desc = node->GetOpDesc();
  const Operator op = OpDescUtils::CreateOperatorFromNode(node);

  ffts::ThreadSliceMapDyPtr slice_info_ptr = std::make_shared<ffts::ThreadSliceMapDy>();
  vector<int64_t> vec_1;
  vec_1.push_back(1);
  vector<vector<int64_t>> vec_2;
  vec_2.push_back(vec_1);
  vec_2.push_back(vec_1);
  std::vector<uint32_t> input_tensor_indexes = {0,1};
  std::vector<uint32_t> output_tensor_indexes = {0};
  slice_info_ptr->parallel_window_size = 2;
  slice_info_ptr->slice_instance_num = 2;
  slice_info_ptr->input_tensor_slice.push_back(vec_2);
  slice_info_ptr->input_tensor_slice.push_back(vec_2);
  slice_info_ptr->output_tensor_slice.push_back(vec_2);
  slice_info_ptr->output_tensor_slice.push_back(vec_2);
  slice_info_ptr->input_tensor_indexes = input_tensor_indexes;
  slice_info_ptr->output_tensor_indexes = output_tensor_indexes;

  (void)op_desc->SetExtAttr(ffts::kAttrSgtStructInfoDy, slice_info_ptr);
  GeShape shape({4,1,3,4,16});
  std::vector<OpRunInfoV2> op_run_infos;
  fe::PlatFormInfos platform_infos;
  // without compile info json, tiling return failed
  EXPECT_EQ(FftsRtParseAndTiling(op, platform_infos, op_run_infos), ge::GRAPH_FAILED);

  string compile_info_key = "compile_info_key";
  string compile_info_json = "compile_info_json";
  (void)ge::AttrUtils::SetStr(op_desc, COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(op_desc, COMPILE_INFO_JSON, compile_info_json);
  auto dstAnchor = node->GetInDataAnchor(0);
  ge::AnchorUtils::SetStatus(dstAnchor, ge::ANCHOR_DATA);
  EXPECT_EQ(FftsRtParseAndTiling(op, platform_infos, op_run_infos), ge::GRAPH_SUCCESS);
}

// slice instance over
TEST_F(RegisterOpTilingRT2UT, OpFftsPlusCalculate_2) {
  auto graph = ShareGraph::AicoreGraph();
  auto node = graph->FindNode("add1");
  const auto &op_desc = node->GetOpDesc();
  const Operator op = OpDescUtils::CreateOperatorFromNode(node);

  ffts::ThreadSliceMapDyPtr slice_info_ptr = std::make_shared<ffts::ThreadSliceMapDy>();
  vector<int64_t> vec_1;
  vec_1.push_back(1);
  vector<vector<int64_t>> vec_2;
  vec_2.push_back(vec_1);
  vec_2.push_back(vec_1);
  slice_info_ptr->parallel_window_size = 2;
  slice_info_ptr->slice_instance_num = 4;
  slice_info_ptr->input_tensor_slice.push_back(vec_2);
  slice_info_ptr->input_tensor_slice.push_back(vec_2);
  slice_info_ptr->output_tensor_slice.push_back(vec_2);
  slice_info_ptr->output_tensor_slice.push_back(vec_2);
  slice_info_ptr->input_tensor_indexes.push_back(0);
  slice_info_ptr->output_tensor_indexes.push_back(0);
  (void)op_desc->SetExtAttr(ffts::kAttrSgtStructInfoDy, slice_info_ptr);
  GeShape shape({4,1,3,4,16});
  GeTensorDesc tensor_desc(shape);
  op_desc->AddInputDesc("x", tensor_desc);
  op_desc->AddOutputDesc("y", tensor_desc);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "compile_info_json";
  (void)ge::AttrUtils::SetStr(op_desc, COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(op_desc, COMPILE_INFO_JSON, compile_info_json);
  std::vector<OpRunInfoV2> op_run_infos;
  fe::PlatFormInfos platform_infos;
  EXPECT_EQ(FftsRtParseAndTiling(op, platform_infos, op_run_infos), ge::GRAPH_FAILED);
}

TEST_F(RegisterOpTilingRT2UT, SoftSyncOpRtParseAndTiling) {
  auto graph = ShareGraph::AicoreGraph();
  auto node = graph->FindNode("add1");
  const auto &op_desc = node->GetOpDesc();
  const Operator op = OpDescUtils::CreateOperatorFromNode(node);

  ffts::ThreadSliceMapDyPtr slice_info_ptr = std::make_shared<ffts::ThreadSliceMapDy>();
  vector<int64_t> vec_1;
  vec_1.push_back(1);
  vector<vector<int64_t>> vec_2;
  vec_2.push_back(vec_1);
  vec_2.push_back(vec_1);
  slice_info_ptr->parallel_window_size = 2;
  slice_info_ptr->slice_instance_num = 4;
  slice_info_ptr->input_tensor_slice.push_back(vec_2);
  slice_info_ptr->input_tensor_slice.push_back(vec_2);
  slice_info_ptr->output_tensor_slice.push_back(vec_2);
  slice_info_ptr->output_tensor_slice.push_back(vec_2);
  slice_info_ptr->input_tensor_indexes.push_back(0);
  slice_info_ptr->output_tensor_indexes.push_back(0);
  (void)op_desc->SetExtAttr(ffts::kAttrSgtStructInfoDy, slice_info_ptr);
  GeShape shape({4,1,3,4,16});
  GeTensorDesc tensor_desc(shape);
  op_desc->AddInputDesc("x", tensor_desc);
  op_desc->AddOutputDesc("y", tensor_desc);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "compile_info_json";
  (void)ge::AttrUtils::SetStr(op_desc, COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(op_desc, COMPILE_INFO_JSON, compile_info_json);
  (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_STATIC_TO_DYNAMIC_SOFT_SYNC_OP, true);
  fe::PlatFormInfos platform_infos;
  OpRunInfoV2 run_info;
  auto space_registry = SpaceRegistryFaker().Build();
  gert::OpImplSpaceRegistryArray space_registries;
  space_registries[static_cast<size_t>(ge::OppImplVersion::kOpp)] = space_registry;
  auto ret = SoftSyncOpRtParseAndTiling(op, platform_infos, run_info, space_registries);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}
} // namespace optiling
