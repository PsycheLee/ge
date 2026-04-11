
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

static void SetupConv2DShapeEnv(ShapeEnvAttr& shape_env, int64_t s1_val, int64_t s2_val,
                                 int64_t s3_val, int64_t s4_val, int64_t s5_val = 0,
                                 int64_t s6_val = 0, int64_t s7_val = 0) {
  auto s1 = shape_env.CreateSymbol(s1_val, MakeShared<GraphInputShapeSourceStub>(0, 1));
  auto s2 = shape_env.CreateSymbol(s2_val, MakeShared<GraphInputShapeSourceStub>(0, 2));
  auto s3 = shape_env.CreateSymbol(s3_val, MakeShared<GraphInputShapeSourceStub>(0, 3));
  auto s4 = shape_env.CreateSymbol(s4_val, MakeShared<GraphInputShapeSourceStub>(0, 4));
  if (s5_val > 0) {
    (void)shape_env.CreateSymbol(s5_val, MakeShared<GraphInputShapeSourceStub>(0, 5));
  }
  if (s6_val > 0) {
    (void)shape_env.CreateSymbol(s6_val, MakeShared<GraphInputShapeSourceStub>(0, 6));
  }
  if (s7_val > 0) {
    (void)shape_env.CreateSymbol(s7_val, MakeShared<GraphInputShapeSourceStub>(0, 7));
  }
}

static void CleanupTestEnv() {
  SetCurShapeEnvContext(nullptr);
  ge::PlatformContext::GetInstance().Reset();
  RuntimeStub::Reset();
}

static bool RunLoweringPipeline(ge::ComputeGraphPtr cg) {
  ge::AscIrLowerer lowerer;
  if (lowerer.Lowering(cg) != GRAPH_SUCCESS) {
    return false;
  }
  if (asc_adapt::GeFallback(cg) != GRAPH_SUCCESS) {
    return false;
  }
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(
      std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  if (fusion_strategy_solver.Fuse(cg) != SUCCESS) {
    return false;
  }
  if (lowerer.Lifting(cg) != GRAPH_SUCCESS) {
    return false;
  }
  AscBackendPostProcessor post_processor;
  return post_processor.Do(cg) == SUCCESS;
}

static bool FindConv2DNodeInAscBackend(ge::ComputeGraphPtr cg,
                                       const std::vector<std::string>& node_types) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            for (const auto &node_type : node_types) {
              if (asc_node->GetType() == node_type) {
                return true;
              }
            }
          }
        }
      }
    }
  }
  return false;
}

static bool FindConv2DNodeAndVerifyOffsetX(ge::ComputeGraphPtr cg,
                                           const std::vector<std::string>& node_types,
                                           int64_t expected_offset_x) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            for (const auto &node_type : node_types) {
              if (asc_node->GetType() == node_type) {
                auto op_desc = asc_node->GetOpDesc();
                const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
                if (node_attr != nullptr && node_attr->ir_attr != nullptr) {
                  if (node_type == "Conv2DBias") {
                    auto conv_attr = node_attr->ir_attr->DownCastTo<
                        ge::ascir_op::Conv2DBias::AscConv2DBiasIrAttrDef>();
                    if (conv_attr != nullptr) {
                      int64_t offset_x_attr;
                      (void)conv_attr->GetOffset_x(offset_x_attr);
                      if (offset_x_attr != expected_offset_x) {
                        return false;
                      }
                    }
                  } else if (node_type == "Conv2D") {
                    auto conv_attr = node_attr->ir_attr->DownCastTo<
                        ge::ascir_op::Conv2D::AscConv2DIrAttrDef>();
                    if (conv_attr != nullptr) {
                      int64_t offset_x_attr;
                      (void)conv_attr->GetOffset_x(offset_x_attr);
                      if (offset_x_attr != expected_offset_x) {
                        return false;
                      }
                    }
                  }
                }
                return true;
              }
            }
          }
        }
      }
    }
  }
  return false;
}

static bool LoweringOnly(ge::ComputeGraphPtr cg) {
  ge::AscIrLowerer lowerer;
  return lowerer.Lowering(cg) == GRAPH_SUCCESS;
}

static bool FindConv2DNodeAndVerifyAttrs(ge::ComputeGraphPtr cg,
                                         const std::string& node_type,
                                         const std::vector<int64_t>& expected_strides,
                                         const std::vector<int64_t>& expected_pads,
                                         const std::vector<int64_t>& expected_dilations,
                                         int64_t expected_groups,
                                         size_t min_inputs,
                                         size_t min_outputs) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == node_type) {
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              if (node_attr == nullptr || node_attr->ir_attr == nullptr) {
                continue;
              }
              if (node_type == "Conv2D") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<
                    ge::ascir_op::Conv2D::AscConv2DIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups ||
                    op_desc->GetInputsSize() < min_inputs ||
                    op_desc->GetOutputsSize() < min_outputs) {
                  continue;
                }
                return true;
              } else if (node_type == "Conv2DBias") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<
                    ge::ascir_op::Conv2DBias::AscConv2DBiasIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups ||
                    op_desc->GetInputsSize() < min_inputs ||
                    op_desc->GetOutputsSize() < min_outputs) {
                  continue;
                }
                return true;
              } else if (node_type == "Conv2DOffset") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<
                    ge::ascir_op::Conv2DOffset::AscConv2DOffsetIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups ||
                    op_desc->GetInputsSize() < min_inputs ||
                    op_desc->GetOutputsSize() < min_outputs) {
                  continue;
                }
                return true;
              } else if (node_type == "Conv2DOffsetBias") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<
                    ge::ascir_op::Conv2DOffsetBias::AscConv2DOffsetBiasIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups ||
                    op_desc->GetInputsSize() < min_inputs ||
                    op_desc->GetOutputsSize() < min_outputs) {
                  continue;
                }
                return true;
              }
            }
          }
        }
      }
    }
  }
  return false;
}

static bool VerifyConv2DNodeAttrs(ge::ComputeGraphPtr cg, const std::string& node_type,
                                   const std::vector<int64_t>& expected_strides,
                                   const std::vector<int64_t>& expected_pads,
                                   const std::vector<int64_t>& expected_dilations,
                                   int64_t expected_groups,
                                   const std::vector<int64_t>& expected_in0_repeats,
                                   const std::vector<int64_t>& expected_in1_repeats,
                                   const std::vector<int64_t>& expected_in2_repeats,
                                   const std::vector<int64_t>& expected_in3_repeats,
                                   const std::vector<int64_t>& expected_out0_repeats) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() == "AscBackend") {
      const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      if (attr != nullptr) {
        const auto &asc_graph = attr->GetAscGraph();
        if (asc_graph != nullptr) {
          for (const auto &asc_node : asc_graph->GetAllNodes()) {
            if (asc_node->GetType() == node_type) {
              auto op_desc = asc_node->GetOpDesc();
              const auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
              if (node_attr == nullptr || node_attr->ir_attr == nullptr) {
                continue;
              }
              if (node_type == "Conv2D") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2D::AscConv2DIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups) {
                  continue;
                }
              } else if (node_type == "Conv2DBias") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DBias::AscConv2DBiasIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups) {
                  continue;
                }
              } else if (node_type == "Conv2DOffset") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DOffset::AscConv2DOffsetIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups) {
                  continue;
                }
              } else if (node_type == "Conv2DOffsetBias") {
                auto conv_attr = node_attr->ir_attr->DownCastTo<ge::ascir_op::Conv2DOffsetBias::AscConv2DOffsetBiasIrAttrDef>();
                if (conv_attr == nullptr) {
                  continue;
                }
                std::vector<int64_t> strides;
                (void)conv_attr->GetStrides(strides);
                std::vector<int64_t> pads;
                (void)conv_attr->GetPads(pads);
                std::vector<int64_t> dilations;
                (void)conv_attr->GetDilations(dilations);
                int64_t groups;
                (void)conv_attr->GetGroups(groups);
                if (strides != expected_strides || pads != expected_pads ||
                    dilations != expected_dilations || groups != expected_groups) {
                  continue;
                }
              }
              if (RepeatsToInt64Vec(asc_node->inputs[0].attr.repeats) != expected_in0_repeats ||
                  RepeatsToInt64Vec(asc_node->inputs[1].attr.repeats) != expected_in1_repeats ||
                  RepeatsToInt64Vec(asc_node->outputs[0].attr.repeats) != expected_out0_repeats) {
                continue;
              }
              if (!expected_in2_repeats.empty() &&
                  (asc_node->inputs.size() < 3 ||
                   RepeatsToInt64Vec(asc_node->inputs[2].attr.repeats) != expected_in2_repeats)) {
                continue;
              }
               if (!expected_in3_repeats.empty() &&
                  (asc_node->inputs.size() < 4 ||
                   RepeatsToInt64Vec(asc_node->inputs[3].attr.repeats) != expected_in3_repeats)) {
                continue;
              }
              return true;
            }
          }
        }
      }
    }
  }
  return false;
}

static void BuildConv2DWithAddGraph(es::Graph* graph,
                                     const std::string& x_shape,
                                     const std::string& filter_shape,
                                     const std::string& bias_shape,
                                     const std::vector<int64_t>& strides,
                                     const std::vector<int64_t>& pads,
                                     const std::vector<int64_t>& dilations,
                                     int64_t groups,
                                     const std::string& data_format,
                                     int64_t offset_x,
                                     const std::string& out_shape,
                                     bool has_bias,
                                     bool has_offset_w,
                                     bool set_pad_mode = false,
                                     const std::string& pad_mode = "",
                                     bool set_hf32 = false,
                                     bool enable_hf32 = false) {
  auto data0 = graph->CreateInput(0, "data0", nullptr);
  data0.SetSymbolShape({x_shape});

  auto filter = graph->CreateInput(1, "filter", nullptr);
  filter.SetSymbolShape({filter_shape});

  es::Expression bias_expr;
  if (has_bias) {
    bias_expr = graph->CreateInput(2, "bias", nullptr);
    bias_expr.SetSymbolShape({bias_shape});
  }

  es::Expression offset_w_expr;
  if (has_offset_w) {
    int input_idx = has_bias ? 3 : 2;
    offset_w_expr = graph->CreateInput(input_idx, "offset_w", nullptr);
    offset_w_expr.SetSymbolShape({bias_shape});
    (void)offset_w_expr.GetEsbTensor()->GetProducer()->GetOpDesc()->
        MutableOutputDesc(0)->SetDataType(DT_INT8);
  }

  int input_idx = 0;
  es::Expression conv_input0 = data0;
  es::Expression conv_input1 = filter;
  es::Expression conv_input2 = has_bias ? bias_expr : es::Expression();
  es::Expression conv_input3 = has_offset_w ? offset_w_expr : es::Expression();

  auto conv2d = es::Conv2D(conv_input0, conv_input1, conv_input2, conv_input3,
                            strides, pads, dilations, groups, data_format.c_str(), offset_x);
  conv2d.SetSymbolShape({out_shape});

  if (set_pad_mode) {
    (void)ge::AttrUtils::SetStr(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(),
                                "padding", pad_mode);
  }
  if (set_hf32) {
    (void)ge::AttrUtils::SetBool(conv2d.GetEsbTensor()->GetProducer()->GetOpDesc(),
                                 "enable_hf32", enable_hf32);
  }

  auto data1 = graph->CreateInput(has_bias ? (has_offset_w ? 4 : 3) : (has_offset_w ? 3 : 2), "data1", nullptr);
  data1.SetSymbolShape({out_shape});

  auto add = es::Add(conv2d, data1);
  add.SetSymbolShape({out_shape});
  graph->SetOutput(add, 0);
}

static void BuildConv2DGraph(es::Graph* graph,
                             const std::string& x_shape,
                             const std::string& filter_shape,
                             const std::string& bias_shape,
                             const std::vector<int64_t>& strides,
                             const std::vector<int64_t>& pads,
                             const std::vector<int64_t>& dilations,
                             int64_t groups,
                             const std::string& data_format,
                             int64_t offset_x,
                             const std::string& out_shape,
                             bool has_bias,
                             bool has_offset_w) {
  auto data0 = graph->CreateInput(0, "data0", nullptr);
  data0.SetSymbolShape({x_shape});

  auto filter = graph->CreateInput(1, "filter", nullptr);
  filter.SetSymbolShape({filter_shape});

  es::Expression bias_expr;
  if (has_bias) {
    bias_expr = graph->CreateInput(2, "bias", nullptr);
    bias_expr.SetSymbolShape({bias_shape});
  }

  es::Expression offset_w_expr;
  if (has_offset_w) {
    int input_idx = has_bias ? 3 : 2;
    offset_w_expr = graph->CreateInput(input_idx, "offset_w", nullptr);
    offset_w_expr.SetSymbolShape({bias_shape});
    (void)offset_w_expr.GetEsbTensor()->GetProducer()->GetOpDesc()->
        MutableOutputDesc(0)->SetDataType(DT_INT8);
  }

  es::Expression conv_input2 = has_bias ? bias_expr : es::Expression();
  es::Expression conv_input3 = has_offset_w ? offset_w_expr : es::Expression();

  auto conv2d = es::Conv2D(data0, filter, conv_input2, conv_input3,
                            strides, pads, dilations, groups, data_format.c_str(), offset_x);
  conv2d.SetSymbolShape({out_shape});

  graph->SetOutput(conv2d, 0);
}

static void SetInt8InputTypesForConv2D(ge::ComputeGraphPtr cg) {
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
}

class UTestLoweringAndCanfuseV2Conv2D : public testing::Test {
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

TEST_F(UTestLoweringAndCanfuseV2Conv2D, Conv2DNoBiasTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    BuildConv2DGraph(es_graph_.get(), "1,224,224,3", "3,3,3,64", "64",
        {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1, "NHWC", 0,
        "1,224,224,64", false, false);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  (void)shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  SetupConv2DShapeEnv(shape_env, 224, 224, 3, 64);

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  EXPECT_TRUE(VerifyConv2DNodeAttrs(cg, "Conv2D",
      {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1,
      {1, 224, 224, 3}, {3, 3, 3, 64}, {}, {},
      {1, 224, 224, 64}))
      << "Conv2D node not found in AscGraph (2-input without bias)";

  CleanupTestEnv();
}

TEST_F(UTestLoweringAndCanfuseV2Conv2D, Conv2DWithBiasTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    BuildConv2DGraph(es_graph_.get(), "1,224,224,3", "3,3,3,64", "64",
        {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1, "NHWC", 0,
        "1,224,224,64", true, false);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  (void)shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  SetupConv2DShapeEnv(shape_env, 224, 224, 3, 64);

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  EXPECT_TRUE(VerifyConv2DNodeAttrs(cg, "Conv2DBias",
      {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1,
      {1, 224, 224, 3}, {3, 3, 3, 64}, {1, 1, 1, 64}, {},
      {1, 224, 224, 64}))
      << "Conv2DBias node not found in AscGraph (3-input with bias)";

  CleanupTestEnv();
}

TEST_F(UTestLoweringAndCanfuseV2Conv2D, Conv2DWithOffsetWTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    BuildConv2DGraph(es_graph_.get(), "1,224,224,3", "3,3,3,64", "64",
        {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1, "NHWC", 0,
        "1,224,224,64", false, true);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  (void)shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  SetupConv2DShapeEnv(shape_env, 224, 224, 3, 64);

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  SetInt8InputTypesForConv2D(cg);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  EXPECT_TRUE(VerifyConv2DNodeAttrs(cg, "Conv2DOffset",
      {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1,
      {1, 224, 224, 3}, {3, 3, 3, 64}, {1, 1, 1, 64}, {},
      {1, 224, 224, 64}))
      << "Conv2DOffset node not found in AscGraph (3-input with offset_w)";

  CleanupTestEnv();
}

TEST_F(UTestLoweringAndCanfuseV2Conv2D, Conv2DWithBiasAndOffsetWTest) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<RuntimeStubV2Common>();
  RuntimeStub::SetInstance(stub_v2);
  [this]() {
    BuildConv2DGraph(es_graph_.get(), "1,224,224,3", "3,3,3,64", "64",
        {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1, "NHWC", 0,
        "1,224,224,64", true, true);
  }();

  auto shape_env = ShapeEnvAttr(ShapeEnvSetting(false, DynamicMode::kDynamic));
  SetCurShapeEnvContext(&shape_env);
  (void)shape_env.CreateSymbol(1, MakeShared<GraphInputShapeSourceStub>(0, 0));
  SetupConv2DShapeEnv(shape_env, 224, 224, 3, 64);

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  SetInt8InputTypesForConv2D(cg);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);

  EXPECT_TRUE(VerifyConv2DNodeAttrs(cg, "Conv2DOffsetBias",
      {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, 1,
      {1, 224, 224, 3}, {3, 3, 3, 64}, {1, 1, 1, 64}, {1, 1, 1, 64},
      {1, 224, 224, 64}))
      << "Conv2DOffsetBias node not found in AscGraph (4-input with bias and offset_w)";

  CleanupTestEnv();
}

}  // namespace ge
