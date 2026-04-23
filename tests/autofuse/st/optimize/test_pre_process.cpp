/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "schedule_utils.h"
#define private public
#include "optimize/pre_process/pre_process.h"
#include "optimize/pre_process/pre_process_config.h"
#undef private
#include "common/platform_context.h"
#include "ascgraph_info_complete.h"
#include "tests/autofuse/framework/easy_asc_graph/asc_graph_builder.h"
#include "runtime_stub.h"

using namespace ge;
using namespace ge::ascir_op;
using ge::testing::Sym;
using ge::testing::AscGraphBuilder;
using namespace optimize::pre_process;

namespace {

size_t CountNodesByType(AscGraph &graph, const std::string &type) {
  size_t count = 0U;
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetType() == type) {
      ++count;
    }
  }
  return count;
}

std::vector<int64_t> GetNodeOutputAxis(AscGraph &graph, const std::string &node_name) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == node_name) {
      auto desc = node->GetOpDesc();
      if (desc == nullptr) return {};
      auto output_desc = desc->MutableOutputDesc(0);
      if (output_desc == nullptr) return {};
      auto attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      if (attr == nullptr) return {};
      return attr->axis;
    }
  }
  return {};
}

std::vector<ge::Expression> GetNodeOutputRepeats(AscGraph &graph, const std::string &node_name) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == node_name) {
      auto desc = node->GetOpDesc();
      if (desc == nullptr) return {};
      auto output_desc = desc->MutableOutputDesc(0);
      if (output_desc == nullptr) return {};
      auto attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      if (attr == nullptr) return {};
      return attr->repeats;
    }
  }
  return {};
}

bool HasEdge(AscGraph &graph, const std::string &src_name, const std::string &dst_name) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == src_name) {
      for (const auto &out_anchor : node->GetAllOutDataAnchors()) {
        for (const auto &peer : out_anchor->GetPeerInDataAnchors()) {
          if (peer != nullptr && peer->GetOwnerNode()->GetName() == dst_name) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

class TestPreProcessST : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v1 = std::make_shared<RuntimeStub>();
    RuntimeStub::SetInstance(stub_v1);
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
};

}  // namespace

// ==================== 端到端: Transpose + Scalar + fp16 全链路 ====================

TEST_F(TestPreProcessST, FullPipeline_TransposeScalarFp16_AllHandled) {
  // 两个 load 分别 transpose，加上 scalar，全部 fp16
  auto graph = AscGraphBuilder("st_full_pipeline")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0, ge::DT_FLOAT16)
    .Data("data1", 1, ge::DT_FLOAT16)
    .Load("load0", "data0")
    .Load("load1", "data1")
    .Transpose("transpose0", "load0", {1, 0})
    .Transpose("transpose1", "load1", {1, 0})
    .Scalar("scalar0", "0.5", ge::DT_FLOAT16)
    .Add("add0", "transpose0", "scalar0")
    .Mul("mul0", "add0", "transpose1")
    .Store("store0", "mul0")
    .Output("output0", "store0", 0, ge::DT_FLOAT16)
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // transpose 应被删除
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  // scalar 后应插入 broadcast
  EXPECT_GT(CountNodesByType(graph, Broadcast::Type), 0U);
  // scalar 不再直连 add0
  EXPECT_FALSE(HasEdge(graph, "scalar0", "add0"));
}

// ==================== 多分支 Transpose 共享 Scalar ====================

TEST_F(TestPreProcessST, MultiBranchTransposeSharedScalar_AllOptimized) {
  auto graph = AscGraphBuilder("st_multi_branch")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Data("data1", 1)
    .Data("data2", 2)
    .Load("load0", "data0")
    .Load("load1", "data1")
    .Load("load2", "data2")
    .Transpose("transpose0", "load0", {1, 0})
    .Transpose("transpose1", "load1", {1, 0})
    .Transpose("transpose2", "load2", {1, 0})
    .Scalar("alpha", "1.0")
    .Add("add0", "transpose0", "alpha")
    .Mul("mul0", "transpose1", "alpha")
    .Sub("sub0", "transpose2", "alpha")
    .Add("merge0", "add0", "mul0")
    .Add("merge1", "merge0", "sub0")
    .Store("store0", "merge1")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // 3 个 transpose 全部优化掉
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  // alpha 被三个下游共享 → 一个 broadcast
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 1U);
  EXPECT_FALSE(HasEdge(graph, "alpha", "add0"));
  EXPECT_FALSE(HasEdge(graph, "alpha", "mul0"));
  EXPECT_FALSE(HasEdge(graph, "alpha", "sub0"));

  // 计算节点 repeats 应正确
  auto merge1_repeats = GetNodeOutputRepeats(graph, "merge1");
  EXPECT_EQ(merge1_repeats.size(), 2U);
}

// ==================== 3 轴图 + Scalar + fp16 混合 ====================

TEST_F(TestPreProcessST, ThreeAxisWithScalarFp16_DeepChainCorrect) {
  auto graph = AscGraphBuilder("st_3axis_scalar_fp16")
    .Loops({Sym("s0"), Sym("s1"), Sym("s2")})
    .Data("data0", 0, ge::DT_FLOAT16)
    .Data("data1", 1, ge::DT_FLOAT16)
    .Load("load0", "data0")
    .Load("load1", "data1")
    .Transpose("transpose0", "load0", {2, 0, 1})
    .Transpose("transpose1", "load1", {2, 0, 1})
    .Scalar("scale", "2.0", ge::DT_FLOAT16)
    .Mul("mul0", "transpose0", "scale")
    .Add("add0", "mul0", "transpose1")
    .Store("store0", "add0")
    .Output("output0", "store0", 0, ge::DT_FLOAT16)
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // transpose 全部删除
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  // scalar 后有 broadcast
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 1U);
  // repeats 维度正确
  auto add_repeats = GetNodeOutputRepeats(graph, "add0");
  EXPECT_EQ(add_repeats.size(), 3U);
}

// ==================== 部分 Scalar 已有 Broadcast + Transpose 混合 ====================

TEST_F(TestPreProcessST, MixedScalarWithExistingBrcAndTranspose) {
  auto graph = AscGraphBuilder("st_mixed_scalar_transpose")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Data("data1", 1)
    .Load("load0", "data0")
    .Load("load1", "data1")
    // 分支1: transpose + 直连 scalar
    .Transpose("transpose0", "load0", {1, 0})
    .Transpose("transpose1", "load1", {1, 0})
    .Scalar("scalar0", "1.0")
    .Add("add0", "transpose0", "scalar0")
    // 分支2: scalar 已有 broadcast，不需要再插
    .Scalar("scalar1", "2.0")
    .Broadcast("brc0", "scalar1", {Sym("s0"), Sym("s1")})
    .Mul("mul0", "transpose1", "brc0")
    // 汇合
    .Add("merge0", "add0", "mul0")
    .Store("store0", "merge0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // transpose 全部删除
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  // transpose_optimize 删掉所有 broadcast（包括 brc0），scalar_broadcast_insert 为 scalar0/1 各插 1 个
  size_t brc_after = CountNodesByType(graph, Broadcast::Type);
  EXPECT_EQ(brc_after, 2U);
  // scalar0/1 不再直连计算节点
  EXPECT_FALSE(HasEdge(graph, "scalar0", "add0"));
  EXPECT_FALSE(HasEdge(graph, "scalar1", "mul0"));
}

// ==================== 只有一个 Transpose → 不优化，但 Scalar 仍插 Broadcast ====================

TEST_F(TestPreProcessST, SingleTranspose_SkippedButScalarHandled) {
  auto graph = AscGraphBuilder("st_single_trans_scalar")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Load("load0", "data0")
    .Transpose("transpose0", "load0", {1, 0})
    .Scalar("scalar0", "1.0")
    .Add("add0", "transpose0", "scalar0")
    .Store("store0", "add0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // 单个 transpose 不优化
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 1U);
  // scalar 仍需插 broadcast
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 1U);
  EXPECT_FALSE(HasEdge(graph, "scalar0", "add0"));
}

// ==================== 纯 Scalar 图（无 Load/Transpose）→ 只插 Broadcast ====================

TEST_F(TestPreProcessST, PureScalarGraph_OnlyBroadcastInserted) {
  auto graph = AscGraphBuilder("st_pure_scalar")
    .Loops({Sym("s0")})
    .Scalar("s0", "1.0")
    .Scalar("s1", "2.0")
    .Add("add0", "s0", "s1")
    .Store("store0", "add0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // 两个 scalar 各插一个 broadcast
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 2U);
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  EXPECT_FALSE(HasEdge(graph, "s0", "add0"));
  EXPECT_FALSE(HasEdge(graph, "s1", "add0"));
}

// ==================== 多 dtype Scalar：fp16/bf16/fp32 各自 dtype 正确 ====================

TEST_F(TestPreProcessST, MultiDtypeScalars_EachBroadcastMatchesDtype) {
  auto graph = AscGraphBuilder("st_multi_dtype_scalars")
    .Loops({Sym("s0")})
    .Data("data0", 0)
    .Load("load0", "data0")
    .Scalar("fp16_s", "1.0", ge::DT_FLOAT16)
    .Scalar("bf16_s", "2.0", ge::DT_BF16)
    .Scalar("fp32_s", "3.0")
    .Mul("mul0", "load0", "fp16_s")
    .Add("add0", "mul0", "bf16_s")
    .Sub("sub0", "add0", "fp32_s")
    .Store("store0", "sub0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // 3 个 scalar 各插 1 个 broadcast
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 3U);

  // improve_precision 会把 fp16/bf16 提升为 fp32，所以 broadcast dtype 都应为 fp32
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetType() == Broadcast::Type) {
      auto desc = node->GetOpDesc();
      ASSERT_TRUE(desc != nullptr);
      auto out_dtype = desc->MutableOutputDesc(0)->GetDataType();
      EXPECT_EQ(out_dtype, ge::DT_FLOAT);
    }
  }
}

// ==================== Transpose + Broadcast 混合图端到端 ====================

TEST_F(TestPreProcessST, TransposeAndBroadcastMixed_AllDeletedEndToEnd) {
  auto graph = AscGraphBuilder("st_trans_brc_mixed")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Data("data1", 1)
    .Load("load0", "data0")
    .Load("load1", "data1")
    .Transpose("transpose0", "load0", {1, 0})
    .Transpose("transpose1", "load1", {1, 0})
    .Broadcast("brc0", "load0", {Sym("s0"), Sym("s1")})
    .Add("add0", "transpose0", "brc0")
    .Store("store0", "add0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // transpose 和 broadcast 都应被优化掉
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 0U);
}

// ==================== Transpose 黑名单节点 Load/Store 轴不变 ====================

TEST_F(TestPreProcessST, TransposeOptimize_BlacklistNodesAxisPreserved) {
  auto graph = AscGraphBuilder("st_blacklist_axis")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Data("data1", 1)
    .Load("load0", "data0")
    .Load("load1", "data1")
    .Transpose("transpose0", "load0", {1, 0})
    .Transpose("transpose1", "load1", {1, 0})
    .Add("add0", "transpose0", "transpose1")
    .Store("store0", "add0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto load_axis_before = GetNodeOutputAxis(graph, "load0");
  auto store_axis_before = GetNodeOutputAxis(graph, "store0");

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  auto load_axis_after = GetNodeOutputAxis(graph, "load0");
  auto store_axis_after = GetNodeOutputAxis(graph, "store0");

  EXPECT_EQ(load_axis_before, load_axis_after);
  EXPECT_EQ(store_axis_before, store_axis_after);

  // 非 blacklist 节点 axis 应该有 2 个维度
  auto add_axis = GetNodeOutputAxis(graph, "add0");
  EXPECT_EQ(add_axis.size(), 2U);
}

// ==================== 空图和无 Scalar/Transpose 的图不受影响 ====================

TEST_F(TestPreProcessST, NoScalarNoTranspose_CompletelyUnchanged) {
  auto graph = AscGraphBuilder("st_no_special_nodes")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Data("data1", 1)
    .Load("load0", "data0")
    .Load("load1", "data1")
    .Add("add0", "load0", "load1")
    .Mul("mul0", "add0", "add0")
    .Store("store0", "mul0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto node_count_before = AscGraphUtils::GetComputeGraph(graph)->GetAllNodes().size();

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  auto node_count_after = AscGraphUtils::GetComputeGraph(graph)->GetAllNodes().size();
  EXPECT_EQ(node_count_before, node_count_after);
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 0U);
}

// ==================== 菱形图: 一个 Load 出两个 Transpose，再汇合 ====================

TEST_F(TestPreProcessST, DiamondTransposeMerge_ScalarOnBothBranches) {
  auto graph = AscGraphBuilder("st_diamond_trans_scalar")
    .Loops({Sym("s0"), Sym("s1")})
    .Data("data0", 0)
    .Load("load0", "data0")
    .Transpose("transpose0", "load0", {1, 0})
    .Transpose("transpose1", "load0", {1, 0})
    .Scalar("scalar0", "1.0")
    .Scalar("scalar1", "2.0")
    .Add("add0", "transpose0", "scalar0")
    .Mul("mul0", "transpose1", "scalar1")
    .Add("merge0", "add0", "mul0")
    .Store("store0", "merge0")
    .Output("output0", "store0")
    .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  PreProcess preprocessor;
  ASSERT_EQ(preprocessor.Run(graph), ge::SUCCESS);

  // 2 个 transpose 优化掉
  EXPECT_EQ(CountNodesByType(graph, Transpose::Type), 0U);
  // 2 个 scalar 各插 1 个 broadcast
  EXPECT_EQ(CountNodesByType(graph, Broadcast::Type), 2U);
  EXPECT_FALSE(HasEdge(graph, "scalar0", "add0"));
  EXPECT_FALSE(HasEdge(graph, "scalar1", "mul0"));
}
