/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "gtest/gtest.h"
#define private public
#include "expr_gen/arg_list_reorder.h"

namespace att {
namespace {
std::map<std::string, size_t> BuildArgIdMap(const std::vector<AttAxisPtr> &arg_list) {
  std::map<std::string, size_t> arg_id_map;
  for (size_t i = 0; i < arg_list.size(); i++) {
    arg_id_map[arg_list[i]->name] = i;
  }
  return arg_id_map;
}

struct LayerNormTestCtx {
  std::unique_ptr<SubAxis> z0 = std::make_unique<SubAxis>();
  std::unique_ptr<SubAxis> z1 = std::make_unique<SubAxis>();
  std::unique_ptr<SubAxis> z2 = std::make_unique<SubAxis>();
  std::unique_ptr<SubAxis> z0z1 = std::make_unique<SubAxis>();
  std::unique_ptr<SubAxis> z0z1t = std::make_unique<SubAxis>();
  std::unique_ptr<SubAxis> z2t = std::make_unique<SubAxis>();
  std::shared_ptr<TuningSpace> tuning_space = std::make_shared<TuningSpace>();
  ModelInfo model_info;

  LayerNormTestCtx() {
    z0->name = "z0";
    z1->name = "z1";
    z2->name = "z2";
    z0z1->name = "z0z1";
    z0z1t->name = "z0z1t";
    z2t->name = "z2t";

    auto att_z0 = std::make_shared<AttAxis>();
    auto att_z1 = std::make_shared<AttAxis>();
    auto att_z2 = std::make_shared<AttAxis>();
    auto att_z0z1 = std::make_shared<AttAxis>();
    auto att_z0z1t = std::make_shared<AttAxis>();
    auto att_z2t = std::make_shared<AttAxis>();

    att_z0->name = "z0";
    att_z1->name = "z1";
    att_z2->name = "z2";
    att_z0z1->name = "z0z1";
    att_z0z1t->name = "z0z1t";
    att_z2t->name = "z2t";

    att_z0z1->from_axis.emplace_back(att_z0.get());
    att_z0z1->from_axis.emplace_back(att_z1.get());
    att_z0z1t->from_axis.emplace_back(att_z0z1.get());
    att_z2t->from_axis.emplace_back(att_z2.get());

    model_info.arg_list = {att_z0, att_z1, att_z2, att_z0z1, att_z0z1t, att_z2t};
  }

  NodeInfo BuildNode(const std::string &node_name, const std::string &input_tensor_name,
                     const std::string &output_tensor_name) {
    NodeInfo node;
    auto tensor_in = std::make_shared<Tensor>();
    auto tensor_out = std::make_shared<Tensor>();

    z0z1t->is_node_innerest_dim = true;
    tensor_in->name = input_tensor_name;
    tensor_in->dim_info = {z0z1t.get(), z2t.get()};
    tensor_in->repeat = {ge::Symbol("z0z1t_size"), ge::Symbol("z2t_size")};
    tensor_in->stride = {ge::Symbol("z2t_size"), ge::Symbol(1, "ONE")};
    tensor_out->name = output_tensor_name;
    tensor_out->dim_info = {z0z1t.get(), z2t.get()};
    tensor_out->repeat = {ge::Symbol(1, "ONE"), ge::Symbol("z2t_size")};
    tensor_out->stride = {ge::Symbol(0, "ZERO"), ge::Symbol(1, "ONE")};

    node.name = node_name;
    node.node_type = "LayerNorm";
    node.inputs = {tensor_in};
    node.outputs = {tensor_out};
    return node;
  }

  void Finalize(const NodeInfo &node) {
    tuning_space->node_infos = {node};
    tuning_space->sub_axes.emplace_back(std::move(z0));
    tuning_space->sub_axes.emplace_back(std::move(z1));
    tuning_space->sub_axes.emplace_back(std::move(z2));
    tuning_space->sub_axes.emplace_back(std::move(z0z1));
    tuning_space->sub_axes.emplace_back(std::move(z0z1t));
    tuning_space->sub_axes.emplace_back(std::move(z2t));
  }
};
}  // namespace

class TestArgListReorder : public ::testing::Test {
 public:
  static void TearDownTestCase() { std::cout << "Test end." << std::endl; }
  static void SetUpTestCase() { std::cout << "Test begin." << std::endl; }
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(TestArgListReorder, case0) {
  auto M = ge::Symbol("M");
  auto K = ge::Symbol("K");
  auto N = ge::Symbol("N");
  auto MM = ge::Symbol("MM");
  auto KK = ge::Symbol("KK");
  auto NN = ge::Symbol("NN");
  auto ONE = ge::Symbol(1, "ONE");
  auto ZERO = ge::Symbol(0, "ZERO");

  auto m = std::make_unique<SubAxis>();
  auto k = std::make_unique<SubAxis>();
  auto n = std::make_unique<SubAxis>();
  m->name = "m";
  k->name = "k";
  n->name = "n";
  n->is_node_innerest_dim = true;

  auto tensor00 = std::make_shared<Tensor>();
  tensor00->name = "MatMul_input_0";
  tensor00->dim_info = {m.get(), k.get()};
  tensor00->repeat = {M, K};
  tensor00->stride = {MM, KK};
  auto tensor01 = std::make_shared<Tensor>();
  tensor01->name = "MatMul_input_1";
  tensor01->dim_info = {k.get(), n.get()};
  tensor01->repeat = {K, N};
  tensor01->stride = {KK, NN};
  auto tensor02 = std::make_shared<Tensor>();
  tensor02->name = "MatMul_output_0";
  tensor02->dim_info = {m.get(), n.get(), k.get()};
  tensor02->repeat = {M, N, ONE};
  tensor02->stride = {MM, NN, ZERO};

  NodeInfo MatMul;
  MatMul.name = "MatMul";
  MatMul.node_type = "MatMul";
  MatMul.inputs = {tensor00, tensor01};
  MatMul.outputs = {tensor02};

  auto a = std::make_unique<SubAxis>();
  auto b = std::make_unique<SubAxis>();
  a->name = "a";
  b->name = "b";
  auto A = ge::Symbol("A");
  auto B = ge::Symbol("B");
  auto AA = ge::Symbol("AA");
  auto BB = ge::Symbol("BB");

  auto tensor10 = std::make_shared<Tensor>();
  tensor10->name = "Load_input";
  tensor10->dim_info = {a.get(), b.get()};
  tensor10->repeat = {A, B};
  tensor10->stride = {AA, BB};
  auto tensor11 = std::make_shared<Tensor>();
  tensor11->name = "Load_output";
  tensor11->dim_info = {a.get(), b.get()};
  tensor11->repeat = {A, B};
  tensor11->stride = {AA, BB};

  NodeInfo Load;
  Load.name = "Load";
  Load.node_type = "Load";
  Load.inputs = {tensor10};
  Load.outputs = {tensor11};

  auto tuning_space_ = std::make_shared<TuningSpace>();
  tuning_space_->node_infos = {MatMul, Load};
  tuning_space_->sub_axes.emplace_back(std::move(m));
  tuning_space_->sub_axes.emplace_back(std::move(k));
  tuning_space_->sub_axes.emplace_back(std::move(n));
  tuning_space_->sub_axes.emplace_back(std::move(a));
  tuning_space_->sub_axes.emplace_back(std::move(b));

  ModelInfo model_info;
  auto attaxis_m = std::make_shared<AttAxis>();
  auto attaxis_k = std::make_shared<AttAxis>();
  auto attaxis_n = std::make_shared<AttAxis>();
  auto attaxis_a = std::make_shared<AttAxis>();
  auto attaxis_b = std::make_shared<AttAxis>();
  attaxis_m->name = "m";
  attaxis_k->name = "k";
  attaxis_n->name = "n";
  attaxis_a->name = "a";
  attaxis_b->name = "b";
  model_info.arg_list = {attaxis_m, attaxis_k, attaxis_n, attaxis_a, attaxis_b};

  ArgListReorder arg_list_reorder(tuning_space_);
  std::vector<AttAxisPtr> tiling_R_arg_list;
  EXPECT_EQ(arg_list_reorder.SortArgList(model_info.arg_list, tiling_R_arg_list), ge::SUCCESS);
  auto arg_id_map = BuildArgIdMap(model_info.arg_list);
  EXPECT_EQ(arg_id_map["k"], 0);
  EXPECT_EQ(arg_id_map["n"], 1);
}

TEST_F(TestArgListReorder, case1) {
  LayerNormTestCtx ctx;
  auto node = ctx.BuildNode("Node1", "node1_input0", "node1_output0");
  ctx.Finalize(node);

  ArgListReorder arg_list_reorder(ctx.tuning_space);
  std::vector<AttAxisPtr> tiling_R_arg_list;
  EXPECT_EQ(arg_list_reorder.SortArgList(ctx.model_info.arg_list, tiling_R_arg_list), ge::SUCCESS);
  auto arg_id_map = BuildArgIdMap(ctx.model_info.arg_list);
  EXPECT_EQ(arg_id_map["z0z1t"] < arg_id_map["z2t"], true);
}

TEST_F(TestArgListReorder, case2) {
  LayerNormTestCtx ctx;
  auto node = ctx.BuildNode("Node1", "node1_output0", "node1_input0");
  // swap inputs/outputs for case2
  auto tmp = node.inputs;
  node.inputs = node.outputs;
  node.outputs = tmp;
  ctx.Finalize(node);

  ArgListReorder arg_list_reorder(ctx.tuning_space);
  std::vector<AttAxisPtr> tiling_R_arg_list;
  EXPECT_EQ(arg_list_reorder.SortArgList(ctx.model_info.arg_list, tiling_R_arg_list), ge::SUCCESS);
  auto arg_id_map = BuildArgIdMap(ctx.model_info.arg_list);
  EXPECT_EQ(arg_id_map["z0z1t"] < arg_id_map["z2t"], true);
}
}  // namespace att
