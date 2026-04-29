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
#include <vector>
#include <string>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;
using namespace ge::es;

namespace {
bool IsDynamicDim(int64_t dim) {
    return dim < 0;
}
}

class BatchMatmulFlattenPass : public PatternFusionPass {
 public:
  explicit BatchMatmulFlattenPass() : PatternFusionPass() {}

 protected:
  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for BatchMatmulFlattenPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;

    auto builder_v2 = es::EsGraphBuilder("pattern_batchmatmul_v2");
    auto [input_a_v2, input_b_v2] = builder_v2.CreateInputs<2>();
    auto batch_matmul_v2 = es::BatchMatMulV2(input_a_v2, input_b_v2);
    auto graph_v2 = builder_v2.BuildAndReset({batch_matmul_v2});
    auto pattern_v2 = std::make_unique<Pattern>(std::move(*graph_v2));
    pattern_v2->CaptureTensor({*batch_matmul_v2.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern_v2));

    auto builder = es::EsGraphBuilder("pattern_batchmatmul");
    auto [input_a, input_b] = builder.CreateInputs<2>();
    auto batch_matmul = es::BatchMatMul(input_a, input_b);
    auto graph = builder.BuildAndReset({batch_matmul});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*batch_matmul.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));

    return patterns;
  }

  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(0, bmm_node_io) != SUCCESS) {
      std::cout << "GetCapturedTensor failed" << std::endl;
      return false;
    }
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc, input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
      std::cout << "GetInputDesc failed" << std::endl;
      return false;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    if (shape0.GetDimNum() != 3) {
      std::cout << "A is not 3D, skip" << std::endl;
      return false;
    }

    if (shape1.GetDimNum() != 2) {
      std::cout << "B is not 2D, skip" << std::endl;
      return false;
    }

    bool transpose_a = false, transpose_b = false;
    bmm_node.GetAttr("adj_x1", transpose_a);
    bmm_node.GetAttr("adj_x2", transpose_b);

    if (transpose_a || transpose_b) {
      std::cout << "Has transpose attribute, skip" << std::endl;
      return false;
    }

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    bool is_batch_dynamic = IsDynamicDim(batch_size);
    bool is_m_dynamic = IsDynamicDim(m_size);
    bool is_k_dynamic = IsDynamicDim(k_size);
    bool is_n_dynamic = IsDynamicDim(n_size);

    std::cout << "Dimension analysis:" << std::endl;
    std::cout << "  batch: " << batch_size << " (dynamic=" << is_batch_dynamic << ")" << std::endl;
    std::cout << "  m: " << m_size << " (dynamic=" << is_m_dynamic << ")" << std::endl;
    std::cout << "  k: " << k_size << " (dynamic=" << is_k_dynamic << ")" << std::endl;
    std::cout << "  n: " << n_size << " (dynamic=" << is_n_dynamic << ")" << std::endl;

    if (is_k_dynamic) {
      std::cout << "Warning: k is dynamic, will verify at runtime" << std::endl;
    }

    int estimated_nodes = 5;
    if (is_batch_dynamic || is_m_dynamic) {
      estimated_nodes += 1;
      if (is_batch_dynamic) estimated_nodes += 1;
      if (is_m_dynamic) estimated_nodes += 1;
      estimated_nodes += 1;
    }
    if (is_k_dynamic) {
      estimated_nodes += 2;
      if (is_batch_dynamic || is_m_dynamic) {
        estimated_nodes -= 1;
      }
    }
    if (is_n_dynamic) {
      estimated_nodes += 2;
    }

    std::cout << "Estimated nodes: " << estimated_nodes << std::endl;
    std::cout << "Conditions OK, allow fusion" << std::endl;
    return true;
  }

  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for BatchMatmulFlattenPass" << std::endl;

    NodeIo bmm_node_io;
    match_result->GetCapturedTensor(0, bmm_node_io);
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc, input1_desc;
    bmm_node.GetInputDesc(0, input0_desc);
    bmm_node.GetInputDesc(1, input1_desc);

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    bool is_batch_dynamic = IsDynamicDim(batch_size);
    bool is_m_dynamic = IsDynamicDim(m_size);
    bool is_k_dynamic = IsDynamicDim(k_size);
    bool is_n_dynamic = IsDynamicDim(n_size);

    auto replace_graph_builder = es::EsGraphBuilder("replacement_flatten");
    auto [input_a, input_b] = replace_graph_builder.CreateInputs<2>();

    if (!is_batch_dynamic && !is_m_dynamic && !is_k_dynamic && !is_n_dynamic) {
      std::cout << "BuildStaticReplacement: all static" << std::endl;
      return BuildStaticReplacement(replace_graph_builder, input_a, input_b,
                                    batch_size, m_size, k_size, n_size, bmm_node);
    } 
    else if (is_batch_dynamic && !is_m_dynamic && !is_k_dynamic && !is_n_dynamic) {
      std::cout << "BuildDynamicBatchOnly: only batch dynamic" << std::endl;
      return BuildDynamicBatchOnly(replace_graph_builder, input_a, input_b,
                                  m_size, k_size, n_size, bmm_node);
    }
    else {
      std::cout << "BuildDynamicReplacement: mixed dynamic dims" << std::endl;
      return BuildDynamicReplacement(replace_graph_builder, input_a, input_b,
                                    batch_size, m_size, k_size, n_size,
                                    is_batch_dynamic, is_m_dynamic,
                                    is_k_dynamic, is_n_dynamic, bmm_node);
    }
  }

 private:
  GraphUniqPtr BuildStaticReplacement(es::EsGraphBuilder &builder,
                                      es::EsTensorHolder &input_a,
                                      es::EsTensorHolder &input_b,
                                      int64_t batch_size,
                                      int64_t m_size,
                                      int64_t k_size,
                                      int64_t n_size,
                                      const GNode &matched_node) {
    std::cout << "BuildStaticReplacement: batch=" << batch_size << std::endl;

    int64_t flatten_rows = batch_size * m_size;

    auto reshape1_shape = builder.CreateConst(
        std::vector<int64_t>{flatten_rows, k_size},
        std::vector<int64_t>{2}
    );
    auto reshape1 = es::Reshape(input_a, reshape1_shape);

    auto matmul = es::MatMul(reshape1, input_b);

    auto reshape2_shape = builder.CreateConst(
        std::vector<int64_t>{batch_size, m_size, n_size},
        std::vector<int64_t>{3}
    );
    auto reshape2 = es::Reshape(matmul, reshape2_shape);

    auto replace_graph = builder.BuildAndReset({reshape2});

    if (!InferShapeAndCheckSupport(matched_node, *replace_graph)) {
      std::cout << "InferShapeAndCheckSupport failed" << std::endl;
      return nullptr;
    }

    return replace_graph;
  }

  GraphUniqPtr BuildDynamicBatchOnly(es::EsGraphBuilder &builder,
                                     es::EsTensorHolder &input_a,
                                     es::EsTensorHolder &input_b,
                                     int64_t m_size,
                                     int64_t k_size,
                                     int64_t n_size,
                                     const GNode &matched_node) {
    std::cout << "BuildDynamicBatchOnly: m=" << m_size << ", k=" << k_size << ", n=" << n_size << std::endl;

    auto get_shape = es::Shape(input_a, ge::DT_INT64);

    auto slice_offset = builder.CreateConst(std::vector<int64_t>{0}, std::vector<int64_t>{1});
    auto slice_size = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
    auto batch_value = es::Slice(get_shape, slice_offset, slice_size);

    auto m_const = builder.CreateConst(std::vector<int64_t>{m_size}, std::vector<int64_t>{1});
    auto k_const = builder.CreateConst(std::vector<int64_t>{k_size}, std::vector<int64_t>{1});
    auto n_const = builder.CreateConst(std::vector<int64_t>{n_size}, std::vector<int64_t>{1});

    auto batch_m = es::Mul(batch_value, m_const);

    auto concat_axis = builder.CreateScalar(0);
    auto reshape1_shape = es::Concat(concat_axis, {batch_m, k_const}, 2);
    auto reshape1 = es::Reshape(input_a, reshape1_shape);

    auto matmul = es::MatMul(reshape1, input_b);

    auto reshape2_shape = es::Concat(concat_axis, {batch_value, m_const, n_const}, 3);
    auto reshape2 = es::Reshape(matmul, reshape2_shape);

    auto replace_graph = builder.BuildAndReset({reshape2});

    if (!InferShapeAndCheckSupport(matched_node, *replace_graph)) {
      std::cout << "InferShapeAndCheckSupport failed" << std::endl;
      return nullptr;
    }

    return replace_graph;
  }

  GraphUniqPtr BuildDynamicReplacement(es::EsGraphBuilder &builder,
                                       es::EsTensorHolder &input_a,
                                       es::EsTensorHolder &input_b,
                                       int64_t batch_size, int64_t m_size,
                                       int64_t k_size, int64_t n_size,
                                       bool is_batch_dynamic, bool is_m_dynamic,
                                       bool is_k_dynamic, bool is_n_dynamic,
                                       const GNode &matched_node) {
    std::cout << "BuildDynamicReplacement: batch_dyn=" << is_batch_dynamic 
              << ", m_dyn=" << is_m_dynamic 
              << ", k_dyn=" << is_k_dynamic 
              << ", n_dyn=" << is_n_dynamic << std::endl;

    auto slice_offset = builder.CreateConst(std::vector<int64_t>{0}, std::vector<int64_t>{1});
    auto slice_size = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
    auto concat_axis = builder.CreateScalar(0);

    es::EsTensorHolder shape_a, shape_b;
    es::EsTensorHolder b_value, m_value, k_value_a, n_value;

    if (is_batch_dynamic || is_m_dynamic || is_k_dynamic) {
      shape_a = es::Shape(input_a, ge::DT_INT64);

      if (is_batch_dynamic) {
        b_value = es::Slice(shape_a, slice_offset, slice_size);
      }
      if (is_m_dynamic) {
        auto slice_offset_1 = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
        m_value = es::Slice(shape_a, slice_offset_1, slice_size);
      }
      if (is_k_dynamic) {
        auto slice_offset_2 = builder.CreateConst(std::vector<int64_t>{2}, std::vector<int64_t>{1});
        k_value_a = es::Slice(shape_a, slice_offset_2, slice_size);
      }
    }

    if (is_k_dynamic || is_n_dynamic) {
      shape_b = es::Shape(input_b, ge::DT_INT64);

      if (is_n_dynamic) {
        auto slice_offset_1 = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
        n_value = es::Slice(shape_b, slice_offset_1, slice_size);
      }
    }

    es::EsTensorHolder b_const, m_const, k_const, n_const;

    if (!is_batch_dynamic) {
      b_const = builder.CreateConst(std::vector<int64_t>{batch_size}, std::vector<int64_t>{1});
    }
    if (!is_m_dynamic) {
      m_const = builder.CreateConst(std::vector<int64_t>{m_size}, std::vector<int64_t>{1});
    }
    if (!is_k_dynamic) {
      k_const = builder.CreateConst(std::vector<int64_t>{k_size}, std::vector<int64_t>{1});
    }
    if (!is_n_dynamic) {
      n_const = builder.CreateConst(std::vector<int64_t>{n_size}, std::vector<int64_t>{1});
    }

    es::EsTensorHolder b_or_const = is_batch_dynamic ? b_value : b_const;
    es::EsTensorHolder m_or_const = is_m_dynamic ? m_value : m_const;
    auto batch_m = es::Mul(b_or_const, m_or_const);

    es::EsTensorHolder k_or_const = is_k_dynamic ? k_value_a : k_const;
    auto reshape1_shape = es::Concat(concat_axis, {batch_m, k_or_const}, 2);
    auto reshape1 = es::Reshape(input_a, reshape1_shape);

    auto matmul = es::MatMul(reshape1, input_b);

    std::vector<es::EsTensorHolder> reshape2_dims;
    reshape2_dims.push_back(b_or_const);
    reshape2_dims.push_back(m_or_const);
    reshape2_dims.push_back(is_n_dynamic ? n_value : n_const);

    auto reshape2_shape = es::Concat(concat_axis, reshape2_dims, 3);
    auto reshape2 = es::Reshape(matmul, reshape2_shape);

    auto replace_graph = builder.BuildAndReset({reshape2});

    if (!InferShapeAndCheckSupport(matched_node, *replace_graph)) {
      std::cout << "InferShapeAndCheckSupport failed" << std::endl;
      return nullptr;
    }

    return replace_graph;
  }

  bool InferShapeAndCheckSupport(const GNode &matched_node, const Graph &graph) {
    std::vector<ge::Shape> input_shapes;
    auto input_size = matched_node.GetInputsSize();
    for (size_t i = 0; i < input_size; i++) {
      TensorDesc tensor_desc;
      if (matched_node.GetInputDesc(i, tensor_desc) != SUCCESS) {
        std::cout << "GetInputDesc failed for index " << i << std::endl;
        return false;
      }
      input_shapes.emplace_back(tensor_desc.GetShape());
    }

    if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
      std::cout << "InferShape failed" << std::endl;
      return false;
    }
    std::cout << "InferShape success" << std::endl;

    auto nodes = graph.GetAllNodes();
    for (GNode node : nodes) {
      AscendString node_type;
      node.GetType(node_type);
      std::string type_str(node_type.GetString());
      if (type_str == "Const" || type_str == "Data") {
        continue;
      }
      std::cout << "Created node: " << type_str << std::endl;
    }

    std::cout << "InferShapeAndCheckSupport success" << std::endl;
    return true;
  }
};

REG_FUSION_PASS(BatchMatmulFlattenPass).Stage(CustomPassStage::kAfterInferShape);