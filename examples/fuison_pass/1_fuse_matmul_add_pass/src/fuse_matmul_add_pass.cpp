/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#include <iostream>
#include "es_all_ops.h"
#include "ge/pattern_matcher.h"
#include "ge/graph_rewriter.h"
#include "ge/pattern_fusion_pass.h"
#include "ge/fusion_pass_reg.h"

using namespace ge;
using namespace fusion;
// |o>-----------------------------------
// |o>    a  b
// |o>    \ /              a   b    c
// |o>   MatMul  c   ==>   \   |   /
// |o>     \    /            GEMM
// |o>      Add
// |o>-----------------------------------
// 融合说明：本例识别上图中左边的MatMul+Add结构并通过图修改接口替换为右边的单个GEMM节点
// 改图接口返回值说明：本文件中的改图接口需要判断返回值, 基于可读性考虑除了pass入口函数外其他函数中的改图接口只接收返回值
// 但不增加返回值处理代码。如需判断返回值，可配合使用custom_context.SetErrorMessage("xxx")方法
class FuseMatMulAndAddPass : public PatternFusionPass {
protected:
    std::vector<std::unique_ptr<Graph>> PatternGraphs() override {
        std::cout << "Define pattern for FuseMatMulAndAddPass" << std::endl;
        std::vector<std::unique_ptr<Graph>> pattern_graphs;
        // build pattern graph
        auto graph_builder = es::EsGraphBuilder("pattern");
        auto a = graph_builder.CreateInput(0);
        auto b = graph_builder.CreateInput(1);
        auto c = graph_builder.CreateInput(2);

        auto matmul = es::MatMulV2(a, b, nullptr, nullptr, false, false, false);
        auto add = es::Add(c, matmul);
        pattern_graphs.emplace_back(graph_builder.Build({add}));
        return pattern_graphs;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
        return true;
    }
    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult> &match_result) override {
        std::cout << "Define replacement for FuseMatMulAndAddPass" << std::endl;
        auto replace_graph_builder = es::EsGraphBuilder("replacement");
        auto r_a = replace_graph_builder.CreateInput(0);
        auto r_b = replace_graph_builder.CreateInput(1);
        auto r_c = replace_graph_builder.CreateInput(2);
        auto alpha_const = replace_graph_builder.CreateScalar(1);
        auto beta_const = replace_graph_builder.CreateScalar(1);
        auto gemm = es::GEMM(r_a, r_b, r_c, alpha_const, beta_const);
        return replace_graph_builder.Build({gemm});
    }
};
REG_FUSION_PASS(FuseMatMulAndAddPass).Stage(CustomPassStage::kBeforeInferShape);