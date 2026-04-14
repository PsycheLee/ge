
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>

#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "graph/attribute_group/attr_group_shape_env.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_op_types.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h"

#include "pattern_fusion/pattern_fusion.h"
#include "lowering/asc_lowerer/loop_api.h"
#include "lowering/asc_ir_lowerer.h"
#include "can_fuse/fusion_strategy_solver.h"
#include "can_fuse/backend/fusion_decider_registry.h"
#include "can_fuse/backend/asc_backend_fusion_decider.h"
#include "post_process/asc_backend_post_processor.h"
#include "post_process/scheduler_adapter/adaption_fallback_load.h"
#include "utils/auto_fuse_config.h"
#include "backend/backend_spec.h"
#include "ascgen_log.h"

#include "common/util/mem_utils.h"
#include "expression/testcase/source_stub.h"
#include "op_creator_register.h"
#include "all_ops_cpp.h"
#include "compliant_op_desc_builder.h"
#include "esb_graph.h"
#include "platform_context.h"
#include "base/att_const_values.h"
#include "depends/runtime/src/runtime_stub.h"

using namespace std;
using namespace testing;

namespace ge {
using namespace autofuse;
namespace {
struct ScopedEnv {
  explicit ScopedEnv(const char* k, const char* v) : key_(k) {
    old_ = std::getenv(k);
    setenv(k, v, 1);
  }
  ~ScopedEnv() {
    if (old_) setenv(key_, old_, 1);
    else      unsetenv(key_);
  }
private:
  const char* key_;
  const char* old_;
};

template <typename T>
es::Tensor CreateConst(es::Graph &graph, ge::DataType dtype, const std::vector<int64_t> &dims, std::vector<T> value) {
  auto result = es::FileConstant(graph, dims, dtype);
  GeTensorDesc desc(GeShape(dims), ge::FORMAT_ND, dtype);
  GeTensorPtr tensor =
      std::make_shared<GeTensor>(desc, reinterpret_cast<uint8_t *>(value.data()), sizeof(T) * value.size());
  AttrUtils::SetTensor(result.GetEsbTensor()->GetProducer()->GetOpDesc(), "value", tensor);
  result.GetEsbTensor()->GetProducer()->GetOpDesc()->SetType(ge::CONSTANT);
  return result;
}

static std::vector<int64_t> RepeatsToInt64Vec(const std::vector<ge::Expression> &repeats) {
  std::vector<int64_t> result;
  for (const auto &expr : repeats) {
    int64_t val = 0;
    if (expr.IsConstExpr()) {
      (void)expr.GetConstValue(val);
    }
    result.push_back(val);
  }
  return result;
}
}  // namespace

class UTestLoweringAndCanfuseV2_2 : public testing::Test {
 public:
 protected:
  void SetUp() override {
    AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fusion_size = 64U;
    AutoFuseConfig::MutableConfig().MutableLoweringConfig().experimental_lowering_transpose = true;
    AutoFuseConfig::MutableConfig().MutableLoweringConfig().experimental_lowering_split = true;
    AutoFuseConfig::MutableConfig().MutableLoweringConfig().experimental_lowering_matmul = true;
    AutoFuseConfig::MutableConfig().MutableLoweringConfig().experimental_lowering_conv = true;
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    es_graph_ = std::unique_ptr<es::Graph>(new es::Graph("graph"));
    RegisterAllOpCreator();
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
  std::unique_ptr<es::Graph> es_graph_;
};

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DAttrPostProcessPropagation) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto bias = es_graph_->CreateInput(2, "bias", nullptr);
    bias.SetSymbolShape({"64"});

    std::vector<int64_t> strides = {1, 2, 3, 1};
    std::vector<int64_t> pads = {1, 2, 3, 4};
    std::vector<int64_t> dilations = {1, 2, 1, 2};
    int64_t groups = 2;
    std::string data_format = "NHWC";
    int64_t offset_x = 5;

    auto conv2d = es::Conv2D(data0, filter, bias, nullptr, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "112", "74", "32"});

    std::string pad_mode = "SPECIFIC";
    (void)ge::AttrUtils::SetStr(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(), "padding", pad_mode);
    (void)ge::AttrUtils::SetBool(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(), "enable_hf32", true);

    auto data1 = es_graph_->CreateInput(3, "data1", nullptr);
    data1.SetSymbolShape({"1", "112", "74", "32"});

    auto add = es::Add(conv2d, data1);
    add.SetSymbolShape({"1", "112", "74", "32"});
    es_graph_->SetOutput(add, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));
  auto s5 = shape_env.CreateSymbol(112, MakeShared<GraphInputShapeSourceStub>(0, 5));
  auto s6 = shape_env.CreateSymbol(74, MakeShared<GraphInputShapeSourceStub>(0, 6));
  auto s7 = shape_env.CreateSymbol(32, MakeShared<GraphInputShapeSourceStub>(0, 7));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  ASSERT_EQ(asc_adapt::GeFallback(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);

  AscBackendPostProcessor post_processor;
  auto shape_env_attr = cg->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  ASSERT_NE(shape_env_attr, nullptr);
  auto post_result = post_processor.Do(cg);
  EXPECT_EQ(post_result, SUCCESS);

  bool found_conv2d_attr = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2D" || asc_node->GetType() == "Conv2DBias") {
              found_conv2d_attr = true;
              break;
            }
          }
        }
      }
      if (found_conv2d_attr) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_attr) << "Conv2D node not found in AscGraph";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DAttrBoundaryTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto bias = es_graph_->CreateInput(2, "bias", nullptr);
    bias.SetSymbolShape({"64"});

    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string data_format = "NCHW";
    int64_t offset_x = 0;

    auto conv2d = es::Conv2D(data0, filter, bias, nullptr, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "224", "224", "64"});

    auto data1 = es_graph_->CreateInput(3, "data1", nullptr);
    data1.SetSymbolShape({"1", "224", "224", "64"});

    auto add = es::Add(conv2d, data1);
    add.SetSymbolShape({"1", "224", "224", "64"});
    es_graph_->SetOutput(add, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  ASSERT_EQ(asc_adapt::GeFallback(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);

  AscBackendPostProcessor post_processor;
  auto shape_env_attr = cg->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  ASSERT_NE(shape_env_attr, nullptr);
  auto post_result = post_processor.Do(cg);
  EXPECT_EQ(post_result, SUCCESS);

  bool found_conv2d_attr = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2D" || asc_node->GetType() == "Conv2DBias") {
              found_conv2d_attr = true;
              break;
            }
          }
        }
      }
      if (found_conv2d_attr) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_attr) << "Conv2D node not found in AscGraph";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DAttrEdgeBoundaryTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto bias = es_graph_->CreateInput(2, "bias", nullptr);
    bias.SetSymbolShape({"64"});

    std::vector<int64_t> strides = {1, 63, 63, 1};
    std::vector<int64_t> pads = {0, 255, 255, 0};
    std::vector<int64_t> dilations = {1, 255, 255, 1};
    int64_t groups = 1;
    std::string data_format = "NCHW";
    int64_t offset_x = 127;

    auto conv2d = es::Conv2D(data0, filter, bias, nullptr, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "3", "3", "1"});

    std::string pad_mode = "SAME";
    (void)ge::AttrUtils::SetStr(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(), "padding", pad_mode);
    (void)ge::AttrUtils::SetBool(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(), "enable_hf32", false);

    auto data1 = es_graph_->CreateInput(3, "data1", nullptr);
    data1.SetSymbolShape({"1", "3", "3", "1"});

    auto add = es::Add(conv2d, data1);
    add.SetSymbolShape({"1", "3", "3", "1"});
    es_graph_->SetOutput(add, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  ASSERT_EQ(asc_adapt::GeFallback(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);

  AscBackendPostProcessor post_processor;
  auto shape_env_attr = cg->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  ASSERT_NE(shape_env_attr, nullptr);
  auto post_result = post_processor.Do(cg);
  EXPECT_EQ(post_result, SUCCESS);

  bool found_conv2d_attr = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2D" || asc_node->GetType() == "Conv2DBias") {
              found_conv2d_attr = true;
              break;
            }
          }
        }
      }
      if (found_conv2d_attr) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_attr) << "Conv2D node not found in AscGraph";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DAttrOffsetXNegativeTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto bias = es_graph_->CreateInput(2, "bias", nullptr);
    bias.SetSymbolShape({"64"});

    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string data_format = "NCHW";
    int64_t offset_x = -128;

    auto conv2d = es::Conv2D(data0, filter, bias, nullptr, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "224", "224", "64"});

    std::string pad_mode = "VALID";
    (void)ge::AttrUtils::SetStr(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(), "padding", pad_mode);

    auto data1 = es_graph_->CreateInput(3, "data1", nullptr);
    data1.SetSymbolShape({"1", "224", "224", "64"});

    auto add = es::Add(conv2d, data1);
    add.SetSymbolShape({"1", "224", "224", "64"});
    es_graph_->SetOutput(add, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  ASSERT_EQ(asc_adapt::GeFallback(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);

  AscBackendPostProcessor post_processor;
  auto post_result = post_processor.Do(cg);
  EXPECT_EQ(post_result, SUCCESS);

  bool found_conv2d_attr = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2DBias" || asc_node->GetType() == "Conv2D") {
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              if (node_attr != nullptr && node_attr->ir_attr != nullptr) {
                if (asc_node->GetType() == "Conv2DBias") {
                  auto conv2d_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DBias::AscConv2DBiasIrAttrDef>();
                  if (conv2d_attr != nullptr) {
                    int64_t offset_x_attr;
                    (void)conv2d_attr->GetOffset_x(offset_x_attr);
                    EXPECT_EQ(offset_x_attr, -128);
                  }
                } else {
                  auto conv2d_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2D::AscConv2DIrAttrDef>();
                  if (conv2d_attr != nullptr) {
                    int64_t offset_x_attr;
                    (void)conv2d_attr->GetOffset_x(offset_x_attr);
                    EXPECT_EQ(offset_x_attr, -128);
                  }
                }
              }
              found_conv2d_attr = true;
              break;
            }
          }
        }
      }
      if (found_conv2d_attr) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_attr) << "Conv2D node not found in AscGraph";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DNoBiasTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string data_format = "NHWC";
    int64_t offset_x = 0;

    auto conv2d = es::Conv2D(data0, filter, nullptr, nullptr, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "224", "224", "64"});

    es_graph_->SetOutput(conv2d, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  bool found_conv2d = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2D") {
              found_conv2d = true;
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              ASSERT_NE(node_attr, nullptr);
              ASSERT_NE(node_attr->ir_attr, nullptr);
              auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2D::AscConv2DIrAttrDef>();
              ASSERT_NE(conv_attr, nullptr);
              std::vector<int64_t> strides;
              (void)conv_attr->GetStrides(strides);
              EXPECT_EQ(strides, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> pads;
              (void)conv_attr->GetPads(pads);
              EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> dilations;
              (void)conv_attr->GetDilations(dilations);
              EXPECT_EQ(dilations, (std::vector<int64_t>{1, 1, 1, 1}));
              int64_t groups;
              (void)conv_attr->GetGroups(groups);
              EXPECT_EQ(groups, 1);
              ASSERT_GE(op_desc->GetInputsSize(), 2);
              ASSERT_GE(op_desc->GetOutputsSize(), 1);
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 3}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[1].attr.repeats), (std::vector<int64_t>{3, 3, 3, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->outputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 64}));
              break;
            }
          }
        }
      }
      if (found_conv2d) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d) << "Conv2D node not found in AscGraph (2-input without bias)";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DWithBiasTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto bias = es_graph_->CreateInput(2, "bias", nullptr);
    bias.SetSymbolShape({"64"});

    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string data_format = "NHWC";
    int64_t offset_x = 0;

    auto conv2d = es::Conv2D(data0, filter, bias, nullptr, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "224", "224", "64"});

    es_graph_->SetOutput(conv2d, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  bool found_conv2d_bias = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2DBias") {
              found_conv2d_bias = true;
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              ASSERT_NE(node_attr, nullptr);
              ASSERT_NE(node_attr->ir_attr, nullptr);
              auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DBias::AscConv2DBiasIrAttrDef>();
              ASSERT_NE(conv_attr, nullptr);
              std::vector<int64_t> strides;
              (void)conv_attr->GetStrides(strides);
              EXPECT_EQ(strides, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> pads;
              (void)conv_attr->GetPads(pads);
              EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> dilations;
              (void)conv_attr->GetDilations(dilations);
              EXPECT_EQ(dilations, (std::vector<int64_t>{1, 1, 1, 1}));
              int64_t groups;
              (void)conv_attr->GetGroups(groups);
              EXPECT_EQ(groups, 1);
              ASSERT_GE(op_desc->GetInputsSize(), 3);
              ASSERT_GE(op_desc->GetOutputsSize(), 1);
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 3}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[1].attr.repeats), (std::vector<int64_t>{3, 3, 3, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[2].attr.repeats), (std::vector<int64_t>{1, 1, 1, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->outputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 64}));
              break;
            }
          }
        }
      }
      if (found_conv2d_bias) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_bias) << "Conv2DBias node not found in AscGraph (3-input with bias)";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DWithOffsetWTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto offset_w = es_graph_->CreateInput(2, "offset_w", nullptr);
    offset_w.SetSymbolShape({"64"});
    (void)offset_w.GetEsbTensor()->GetProducer()->GetOpDesc()->MutableOutputDesc(0)->SetDataType(DT_INT8);

    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string data_format = "NHWC";
    int64_t offset_x = 0;

    auto conv2d = es::Conv2D(data0, filter, nullptr, offset_w, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "224", "224", "64"});

    es_graph_->SetOutput(conv2d, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  for (auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "Conv2D") {
      auto op_desc = node->GetOpDesc();
      for (size_t i = 0; i < op_desc->GetInputsSize(); ++i) {
        auto input_desc = op_desc->MutableInputDesc(i);
        if (input_desc != nullptr && input_desc->GetShape().GetDims().size() == 1) {
          input_desc->SetDataType(DT_INT8);
        }
      }
    }
  }

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  bool found_conv2d_offset = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2DOffset") {
              found_conv2d_offset = true;
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              ASSERT_NE(node_attr, nullptr);
              ASSERT_NE(node_attr->ir_attr, nullptr);
              auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DOffset::AscConv2DOffsetIrAttrDef>();
              ASSERT_NE(conv_attr, nullptr);
              std::vector<int64_t> strides;
              (void)conv_attr->GetStrides(strides);
              EXPECT_EQ(strides, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> pads;
              (void)conv_attr->GetPads(pads);
              EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> dilations;
              (void)conv_attr->GetDilations(dilations);
              EXPECT_EQ(dilations, (std::vector<int64_t>{1, 1, 1, 1}));
              int64_t groups;
              (void)conv_attr->GetGroups(groups);
              EXPECT_EQ(groups, 1);
              ASSERT_GE(op_desc->GetInputsSize(), 3);
              ASSERT_GE(op_desc->GetOutputsSize(), 1);
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 3}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[1].attr.repeats), (std::vector<int64_t>{3, 3, 3, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[2].attr.repeats), (std::vector<int64_t>{1, 1, 1, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->outputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 64}));
              break;
            }
          }
        }
      }
      if (found_conv2d_offset) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_offset) << "Conv2DOffset node not found in AscGraph (3-input with offset_w)";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

TEST_F(UTestLoweringAndCanfuseV2_2, Conv2DWithBiasAndOffsetWTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"1", "224", "224", "3"});

    auto filter = es_graph_->CreateInput(1, "filter", nullptr);
    filter.SetSymbolShape({"3", "3", "3", "64"});

    auto bias = es_graph_->CreateInput(2, "bias", nullptr);
    bias.SetSymbolShape({"64"});

    auto offset_w = es_graph_->CreateInput(3, "offset_w", nullptr);
    offset_w.SetSymbolShape({"64"});
    (void)offset_w.GetEsbTensor()->GetProducer()->GetOpDesc()->MutableOutputDesc(0)->SetDataType(DT_INT8);

    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string data_format = "NHWC";
    int64_t offset_x = 0;

    auto conv2d = es::Conv2D(data0, filter, bias, offset_w, strides, pads, dilations, groups, data_format.c_str(), offset_x);
    conv2d.SetSymbolShape({"1", "224", "224", "64"});

    es_graph_->SetOutput(conv2d, 0);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  auto s0 = shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  auto s1 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(224, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(3, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(64, MakeShared<GraphInputShapeSourceStub>(0, 4));

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  for (auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "Conv2D") {
      auto op_desc = node->GetOpDesc();
      for (size_t i = 0; i < op_desc->GetInputsSize(); ++i) {
        auto input_desc = op_desc->MutableInputDesc(i);
        if (input_desc != nullptr && input_desc->GetShape().GetDims().size() == 1) {
          input_desc->SetDataType(DT_INT8);
        }
      }
    }
  }

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  bool found_conv2d_offset_bias = false;
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == "Conv2DOffsetBias") {
              found_conv2d_offset_bias = true;
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              ASSERT_NE(node_attr, nullptr);
              ASSERT_NE(node_attr->ir_attr, nullptr);
              auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DOffsetBias::AscConv2DOffsetBiasIrAttrDef>();
              ASSERT_NE(conv_attr, nullptr);
              std::vector<int64_t> strides;
              (void)conv_attr->GetStrides(strides);
              EXPECT_EQ(strides, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> pads;
              (void)conv_attr->GetPads(pads);
              EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));
              std::vector<int64_t> dilations;
              (void)conv_attr->GetDilations(dilations);
              EXPECT_EQ(dilations, (std::vector<int64_t>{1, 1, 1, 1}));
              int64_t groups;
              (void)conv_attr->GetGroups(groups);
              EXPECT_EQ(groups, 1);
              ASSERT_GE(op_desc->GetInputsSize(), 4);
              ASSERT_GE(op_desc->GetOutputsSize(), 1);
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 3}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[1].attr.repeats), (std::vector<int64_t>{3, 3, 3, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[2].attr.repeats), (std::vector<int64_t>{1, 1, 1, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->inputs[3].attr.repeats), (std::vector<int64_t>{1, 1, 1, 64}));
              EXPECT_EQ(RepeatsToInt64Vec(asc_node->outputs[0].attr.repeats), (std::vector<int64_t>{1, 224, 224, 64}));
              break;
            }
          }
        }
      }
      if (found_conv2d_offset_bias) {
        break;
      }
    }
  }
  EXPECT_TRUE(found_conv2d_offset_bias) << "Conv2DOffsetBias node not found in AscGraph (4-input with bias and offset_w)";

  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}
}  // namespace ge
