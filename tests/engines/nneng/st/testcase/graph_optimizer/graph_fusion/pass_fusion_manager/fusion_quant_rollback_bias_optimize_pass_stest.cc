/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#define protected public
#define private public
#include "common/util/op_info_util.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/avgpool_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/conv2d_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/deconvolution_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/dwconv2d_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/fc_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/matmulv2_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/pooling_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/batch_matmulv2_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/conv3d_quant_process_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/quant_bias_optimize_switch_fusion_pass.h"
#include "pass_manager.h"
#include "common/configuration.h"
#include "common/fe_log.h"
#include "fe_llt_utils.h"
#undef protected
#undef private
#include "ops_kernel_info_store_stub.h"

using namespace std;
using namespace ge;
using namespace fe;

#define KERNEL_NUM  2

namespace fe {
class STEST_quant_rollback_bias_optimize_fusion_pass : public testing::Test {
public:
    std::string DATA_TYPE = "Data";

protected:
  void SetUp()
  {
    Configuration::Instance(AI_CORE_NAME).enable_first_layer_quantization_ = false;
    ops_kernel_info_store_ = std::make_shared<OpsKernelInfoStoreStub>();
  }
  std::shared_ptr<ge::OpsKernelInfoStore> ops_kernel_info_store_;

protected:
    /*
     * [original graph]
     *
     * --->cube--->
     *
     * [processed graph]
     *
     *                 offset_const     bias_const
     *                       \              \
     *                        v              v
     * weight_const--->ascendweightquant--->cube--->
     *
     * */
    void InitConvOp(ComputeGraph &graph, NodePtr cube, int cnt)
    {
        // 创建weight_const
        OpDescPtr op_desc_weight_const = std::make_shared<OpDesc>("weight_const_" + std::to_string(cnt), "Const");
        vector<int64_t> dim_weight_const(4, 2);
        dim_weight_const[0] = KERNEL_NUM;
        GeShape weight_const_shape(dim_weight_const);
        GeTensorDesc out_desc_weight_const(weight_const_shape, ge::FORMAT_NCHW);
        op_desc_weight_const->AddOutputDesc(out_desc_weight_const);

        // 创建offset_const
        OpDescPtr op_desc_offset_const = std::make_shared<OpDesc>("offset_const_" + std::to_string(cnt), "Const");
        vector<int64_t> dim_offset_const = {1,1,1,2};
        GeShape offset_const_shape(dim_offset_const);
        GeTensorDesc out_desc_offset_const(offset_const_shape, ge::FORMAT_NCHW);
        op_desc_offset_const->AddOutputDesc(out_desc_offset_const);

        // 创建AscendWeightQuant
        OpDescPtr op_desc_awq = std::make_shared<OpDesc>("awq_" + std::to_string(cnt), "AscendWeightDequant");
        op_desc_awq->AddInputDesc(0, out_desc_weight_const);
        op_desc_awq->AddInputDesc(1, out_desc_offset_const);
        op_desc_awq->AddOutputDesc(out_desc_weight_const);

        // 创建bias_const
        OpDescPtr op_desc_bias_const = std::make_shared<OpDesc>("bias_const_" + std::to_string(cnt), "Const");
        op_desc_bias_const->AddOutputDesc(out_desc_weight_const);

        // 添加node
        NodePtr node_weight_const = graph.AddNode(op_desc_weight_const);
        NodePtr node_offset_const = graph.AddNode(op_desc_offset_const);
        NodePtr node_bias_const = graph.AddNode(op_desc_bias_const);
        NodePtr node_awq = graph.AddNode(op_desc_awq);

        // 构建边
        GraphUtils::AddEdge(node_weight_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(0));
        GraphUtils::AddEdge(node_offset_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(1));
        GraphUtils::AddEdge(node_awq->GetOutDataAnchor(0), cube->GetInDataAnchor(1));
        GraphUtils::AddEdge(node_bias_const->GetOutDataAnchor(0), cube->GetInDataAnchor(2));

        // 设置attr
        AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_GROUP, 1);
        AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_ALGO, -1);
        AttrUtils::SetBool(cube->GetOpDesc(), "bias_term", true);

        vector<int64_t> pad(4, 1);
        AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_PAD, pad);

        vector<int64_t> stride(2, 2);
        AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_STRIDE, stride);
    }

    void InitConv3DOp(ComputeGraph &graph, NodePtr cube, int cnt)
    {
        // 创建weight_const
        OpDescPtr op_desc_weight_const = std::make_shared<OpDesc>("weight_const_" + std::to_string(cnt), "Const");
        vector<int64_t> dim_weight_const{KERNEL_NUM, 1, 1, 2, 20};
        GeShape weight_const_shape(dim_weight_const);
        GeTensorDesc out_desc_weight_const(weight_const_shape, ge::FORMAT_NDHWC);
        op_desc_weight_const->AddOutputDesc(out_desc_weight_const);

        // 创建offset_const
        OpDescPtr op_desc_offset_const = std::make_shared<OpDesc>("offset_const_" + std::to_string(cnt), "Const");
        vector<int64_t> dim_offset_const = {KERNEL_NUM, 1, 1, 2, 20};
        GeShape offset_const_shape(dim_offset_const);
        GeTensorDesc out_desc_offset_const(offset_const_shape, ge::FORMAT_NDHWC);
        op_desc_offset_const->AddOutputDesc(out_desc_offset_const);

        // 创建AscendWeightQuant
        OpDescPtr op_desc_awq = std::make_shared<OpDesc>("awq_" + std::to_string(cnt), "AscendWeightDequant");
        op_desc_awq->AddInputDesc(0, out_desc_weight_const);
        op_desc_awq->AddInputDesc(1, out_desc_offset_const);
        op_desc_awq->AddOutputDesc(out_desc_weight_const);

        // 添加node
        NodePtr node_weight_const = graph.AddNode(op_desc_weight_const);
        NodePtr node_offset_const = graph.AddNode(op_desc_offset_const);
        NodePtr node_awq = graph.AddNode(op_desc_awq);

        // 构建边
        GraphUtils::AddEdge(node_weight_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(0));
        GraphUtils::AddEdge(node_offset_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(1));
        GraphUtils::AddEdge(node_awq->GetOutDataAnchor(0), cube->GetInDataAnchor(1));

        // 设置attr
        AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_GROUP, 1);
        AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_ALGO, -1);
        AttrUtils::SetBool(cube->GetOpDesc(), "bias_term", true);

        vector<int64_t> pad(4, 1);
        AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_PAD, pad);

        vector<int64_t> stride(2, 2);
        AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_STRIDE, stride);
    }

    /*
     * [original graph]
     *
     * --->cube--->
     *
     * [processed graph]
     *
     *                 offset_const
     *                       \
     *                        v
     * weight_const--->ascendweightquant--->cube--->
     *
     * */
    void InitConvOpWithoutBias(ComputeGraph &graph, NodePtr cube, int cnt)
    {
        // 创建weight_const
        OpDescPtr op_desc_weight_const = std::make_shared<OpDesc>("weight_const_" + std::to_string(cnt), "Const");
        vector<int64_t> dim_weight_const(4, 2);
        dim_weight_const[0] = KERNEL_NUM;
        GeShape weight_const_shape(dim_weight_const);
        GeTensorDesc out_desc_weight_const(weight_const_shape, ge::FORMAT_NCHW);
        op_desc_weight_const->AddOutputDesc(out_desc_weight_const);

        // 创建offset_const
        OpDescPtr op_desc_offset_const = std::make_shared<OpDesc>("offset_const_" + std::to_string(cnt), "Const");
        vector<int64_t> dim_offset_const = {1,1,1,2};
        GeShape offset_const_shape(dim_offset_const);
        GeTensorDesc out_desc_offset_const(offset_const_shape, ge::FORMAT_NCHW);
        op_desc_offset_const->AddOutputDesc(out_desc_offset_const);

        // 创建AscendWeightQuant
        OpDescPtr op_desc_awq = std::make_shared<OpDesc>("awq_" + std::to_string(cnt), "AscendWeightDequant");
        op_desc_awq->AddInputDesc(0, out_desc_weight_const);
        op_desc_awq->AddInputDesc(1, out_desc_offset_const);
        op_desc_awq->AddOutputDesc(out_desc_weight_const);

        // 添加node
        NodePtr node_weight_const = graph.AddNode(op_desc_weight_const);
        NodePtr node_offset_const = graph.AddNode(op_desc_offset_const);
        NodePtr node_awq = graph.AddNode(op_desc_awq);

        // 构建边
        GraphUtils::AddEdge(node_weight_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(0));
        GraphUtils::AddEdge(node_offset_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(1));
        GraphUtils::AddEdge(node_awq->GetOutDataAnchor(0), cube->GetInDataAnchor(1));

        // 设置attr
        AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_GROUP, 1);
        AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_ALGO, -1);
        AttrUtils::SetBool(cube->GetOpDesc(), "bias_term", true);

        vector<int64_t> pad(4, 1);
        AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_PAD, pad);

        vector<int64_t> stride(2, 2);
        AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_STRIDE, stride);

    }
    /*
     * [original graph]
     *
     * --->cube--->
     *
     * [processed graph]
     *
     *                 offset_const     bias_const
     *                       \              \
     *                        v              v
     * weight_const--->ascendweightquant--->cube--->
     *
     * */
    void InitInnerProductOp(ComputeGraph &graph, NodePtr cube, int cnt)
    {
      // 创建weight_const
      OpDescPtr op_desc_weight_const = std::make_shared<OpDesc>("weight_const_" + std::to_string(cnt), "Const");
      vector<int64_t> dim_weight_const(2, 2);
      dim_weight_const[0] = KERNEL_NUM;
      GeShape weight_const_shape(dim_weight_const);
      GeTensorDesc out_desc_weight_const(weight_const_shape, ge::FORMAT_NCHW);
      op_desc_weight_const->AddOutputDesc(out_desc_weight_const);

      // 创建offset_const
      OpDescPtr op_desc_offset_const = std::make_shared<OpDesc>("offset_const_" + std::to_string(cnt), "Const");
      vector<int64_t> dim_offset_const = {1,2};
      GeShape offset_const_shape(dim_offset_const);
      GeTensorDesc out_desc_offset_const(offset_const_shape, ge::FORMAT_NCHW);
      op_desc_offset_const->AddOutputDesc(out_desc_offset_const);

      // 创建AscendWeightQuant
      OpDescPtr op_desc_awq = std::make_shared<OpDesc>("awq_" + std::to_string(cnt), "AscendWeightDequant");
      op_desc_awq->AddInputDesc(0, out_desc_weight_const);
      op_desc_awq->AddInputDesc(1, out_desc_offset_const);
      op_desc_awq->AddOutputDesc(out_desc_weight_const);

      // 创建bias_const
      OpDescPtr op_desc_bias_const = std::make_shared<OpDesc>("bias_const_" + std::to_string(cnt), "Const");
      op_desc_bias_const->AddOutputDesc(out_desc_weight_const);

      // 添加node
      NodePtr node_weight_const = graph.AddNode(op_desc_weight_const);
      NodePtr node_offset_const = graph.AddNode(op_desc_offset_const);
      NodePtr node_bias_const = graph.AddNode(op_desc_bias_const);
      NodePtr node_awq = graph.AddNode(op_desc_awq);

      // 构建边
      GraphUtils::AddEdge(node_weight_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(0));
      GraphUtils::AddEdge(node_offset_const->GetOutDataAnchor(0), node_awq->GetInDataAnchor(1));
      GraphUtils::AddEdge(node_awq->GetOutDataAnchor(0), cube->GetInDataAnchor(1));
      GraphUtils::AddEdge(node_bias_const->GetOutDataAnchor(0), cube->GetInDataAnchor(2));

      // 设置attr
      AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_GROUP, 1);
      AttrUtils::SetInt(cube->GetOpDesc(), CONV_ATTR_NAME_ALGO, -1);
      AttrUtils::SetBool(cube->GetOpDesc(), "bias_term", true);

      vector<int64_t> pad(4, 1);
      AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_PAD, pad);

      vector<int64_t> stride(2, 2);
      AttrUtils::SetListInt(cube->GetOpDesc(), CONV_ATTR_NAME_STRIDE, stride);
    }

    void InitInputOpC15(NodePtr node)
    {
        //初始化卷积算子
        int8_t sample_conv_weight[KERNEL_NUM][15][2][2]=
                    {
                         {
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{4,3},{2,1}}
                        },
                        {
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{3,4},{1,2}}
                        }
                    };

        vector<GeTensorPtr> conv_weights = OpDescUtils::MutableWeights(node);

        vector<int64_t> dim(4, 2);
        dim[0] = KERNEL_NUM;
        dim[1] = 15;
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr filter = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_conv_weight, KERNEL_NUM * 15 * 2 * 2 * sizeof(int8_t));

        conv_weights.push_back(filter);
        OpDescUtils::SetWeights(node, conv_weights);
    }

    void InitInputOpC16(NodePtr node)
    {
        //初始化卷积算子
        int8_t sample_conv_weight[KERNEL_NUM][16][2][2]=
                    {
                         {
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}}
                        },
                        {
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}}
                        }
                    };

        vector<GeTensorPtr> conv_weights = OpDescUtils::MutableWeights(node);

        vector<int64_t> dim(4, 2);
        dim[0] = KERNEL_NUM;
        dim[1] = 16;
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr filter = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_conv_weight, KERNEL_NUM * 16 * 2 * 2 * sizeof(int8_t));

        conv_weights.push_back(filter);
        OpDescUtils::SetWeights(node, conv_weights);
    }
    void InitInputOpC20(NodePtr node)
    {
        //初始化卷积算子
        int8_t sample_conv_weight[KERNEL_NUM][20][2][2]=
                    {
                         {
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}},
                            {{1,2},{3,4}},
                            {{4,3},{2,1}}
                        },
                        {
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}},
                            {{2,1},{4,3}},
                            {{3,4},{1,2}}
                        }
                    };

        vector<GeTensorPtr> conv_weights = OpDescUtils::MutableWeights(node);

        vector<int64_t> dim(4, 2);
        dim[0] = KERNEL_NUM;
        dim[1] = 20;
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr filter = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_conv_weight, KERNEL_NUM * 20 * 2 * 2 * sizeof(int8_t));

        conv_weights.push_back(filter);
        OpDescUtils::SetWeights(node, conv_weights);
    }

    void Init5DInputOpC20(NodePtr node)
    {
        //初始化卷积算子
        int8_t sample_conv_weight[KERNEL_NUM][1][1][2][20]=
                 {
                     {
                        {
                            {{1,2,3,4,5,6,7,8,9,8,7,6,5,4,3,2,4,5,6,7},
                             {1,2,3,4,5,6,7,8,9,8,7,6,5,4,3,2,4,5,6,7}}
                        }
                     },
                     {
                        {
                            {{1,2,3,4,5,6,7,8,9,8,7,6,5,4,3,2,4,5,6,7},
                             {1,2,3,4,5,6,7,8,9,8,7,6,5,4,3,2,4,5,6,7}}
                        }
                     }
                 };

        vector<GeTensorPtr> conv_weights = OpDescUtils::MutableWeights(node);

        vector<int64_t> dim{KERNEL_NUM, 1, 1, 2, 20};
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NDHWC);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr filter = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_conv_weight, KERNEL_NUM * 1 * 1 * 2 * 20 * sizeof(int8_t));

        conv_weights.push_back(filter);
        OpDescUtils::SetWeights(node, conv_weights);
    }

    void InitQuantOp(NodePtr node)
    {
        //初始化Bn算子OpDef

        AttrUtils::SetFloat(node->GetOpDesc(), "scale", 1.1);
        AttrUtils::SetFloat(node->GetOpDesc(), "offset", 1.2);

    }

    void InitDequantOp(NodePtr node)
    {
        //初始化Scale算子OpDef

        uint64_t sample_deq_scale[KERNEL_NUM] = {0x00001100392BCD31,
                                                 0x000022003717AB06};
        vector<GeTensorPtr> scale_weights = OpDescUtils::MutableWeights(node);

        vector<int64_t> dim{KERNEL_NUM};
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr scale_weight = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_deq_scale, KERNEL_NUM * sizeof(uint64_t));

        scale_weights.push_back(scale_weight);
        OpDescUtils::SetWeights(node, scale_weights);

    }

    void InitDequantOpBias(NodePtr node)
    {
        //初始化Scale算子OpDef
        
        uint64_t sample_deq_scale[KERNEL_NUM] = {0x00000000392BCD31,
                                                 0x000000003717AB06};
        
        
        
        vector<GeTensorPtr> scale_weights = OpDescUtils::MutableWeights(node);

        vector<int64_t> dim{KERNEL_NUM};
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr scale_weight = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_deq_scale, KERNEL_NUM * sizeof(uint64_t));

        scale_weights.push_back(scale_weight);
        OpDescUtils::SetWeights(node, scale_weights);

    }

    void InitDequantOpBiasSub(NodePtr node)
    {
        //初始化Scale算子OpDef

        uint64_t sample_deq_scale[KERNEL_NUM] = {0x00000000392BCD31,
                                                 0x000000003717AB06};

        vector<GeTensorPtr> scale_weights = OpDescUtils::MutableWeights(node);
        vector<int64_t> dim{KERNEL_NUM};
        GeShape shape(dim);
        GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
        TensorUtils::SetDataOffset(out_desc, 0);

        GeTensorPtr scale_weight = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_deq_scale, KERNEL_NUM * sizeof(uint64_t));
        OpDescUtils::SetWeights(node->GetOpDesc(), scale_weight);

    }

};

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_two_conv_c15_share_one_quant_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b1 = std::make_shared<OpDesc>("B1", "Conv2D");
    OpDescPtr op_desc_c1 = std::make_shared<OpDesc>("C1", "AscendDequant");
    OpDescPtr op_desc_d1 = std::make_shared<OpDesc>("D1", "Relu");
    OpDescPtr op_desc_b2 = std::make_shared<OpDesc>("B2", "Conv2D");
    OpDescPtr op_desc_c2 = std::make_shared<OpDesc>("C2", "AscendDequant");
    OpDescPtr op_desc_d2 = std::make_shared<OpDesc>("D2", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b1->AddInputDesc(out_desc);
    // weight input of op_desc_b1
    op_desc_b1->AddInputDesc(out_desc);
    // bias input of op_desc_b1
    op_desc_b1->AddInputDesc(out_desc);
    op_desc_b1->AddOutputDesc(out_desc);
    op_desc_c1->AddInputDesc(out_desc);
    op_desc_c1->AddOutputDesc(out_desc);
    op_desc_d1->AddInputDesc(out_desc);
    op_desc_b2->AddInputDesc(out_desc);
    // weight input of op_desc_b2
    op_desc_b2->AddInputDesc(out_desc);
    // bias input of op_desc_b2
    op_desc_b2->AddInputDesc(out_desc);
    op_desc_b2->AddOutputDesc(out_desc);
    op_desc_c2->AddInputDesc(out_desc);
    op_desc_c2->AddOutputDesc(out_desc);
    op_desc_d2->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b1 = graph->AddNode(op_desc_b1);
    NodePtr node_c1 = graph->AddNode(op_desc_c1);
    NodePtr node_d1 = graph->AddNode(op_desc_d1);
    NodePtr node_b2 = graph->AddNode(op_desc_b2);
    NodePtr node_c2 = graph->AddNode(op_desc_c2);
    NodePtr node_d2 = graph->AddNode(op_desc_d2);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b1, 0);
    InitDequantOp(node_c1);
    InitConvOp(*graph, node_b2, 1);
    InitDequantOp(node_c2);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b1->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b1->GetOutDataAnchor(0), node_c1->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c1->GetOutDataAnchor(0), node_d1->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b2->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b2->GetOutDataAnchor(0), node_c2->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c2->GetOutDataAnchor(0), node_d2->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 16);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_two_deconv_c15_share_one_quant_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b1 = std::make_shared<OpDesc>("B1", "Conv2D");
    OpDescPtr op_desc_c1 = std::make_shared<OpDesc>("C1", "AscendDequant");
    OpDescPtr op_desc_d1 = std::make_shared<OpDesc>("D1", "Relu");
    OpDescPtr op_desc_b2 = std::make_shared<OpDesc>("B2", "Conv2D");
    OpDescPtr op_desc_c2 = std::make_shared<OpDesc>("C2", "AscendDequant");
    OpDescPtr op_desc_d2 = std::make_shared<OpDesc>("D2", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b1->AddInputDesc(out_desc);
    // weight input of op_desc_b1
    op_desc_b1->AddInputDesc(out_desc);
    // bias input of op_desc_b1
    op_desc_b1->AddInputDesc(out_desc);
    op_desc_b1->AddOutputDesc(out_desc);
    op_desc_c1->AddInputDesc(out_desc);
    op_desc_c1->AddOutputDesc(out_desc);
    op_desc_d1->AddInputDesc(out_desc);
    op_desc_b2->AddInputDesc(out_desc);
    // weight input of op_desc_b2
    op_desc_b2->AddInputDesc(out_desc);
    // bias input of op_desc_b2
    op_desc_b2->AddInputDesc(out_desc);
    op_desc_b2->AddOutputDesc(out_desc);
    op_desc_c2->AddInputDesc(out_desc);
    op_desc_c2->AddOutputDesc(out_desc);
    op_desc_d2->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b1 = graph->AddNode(op_desc_b1);
    NodePtr node_c1 = graph->AddNode(op_desc_c1);
    NodePtr node_d1 = graph->AddNode(op_desc_d1);
    NodePtr node_b2 = graph->AddNode(op_desc_b2);
    NodePtr node_c2 = graph->AddNode(op_desc_c2);
    NodePtr node_d2 = graph->AddNode(op_desc_d2);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b1, 0);
    InitDequantOp(node_c1);
    InitConvOp(*graph, node_b2, 1);
    InitDequantOp(node_c2);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b1->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b1->GetOutDataAnchor(0), node_c1->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c1->GetOutDataAnchor(0), node_d1->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b2->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b2->GetOutDataAnchor(0), node_c2->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c2->GetOutDataAnchor(0), node_d2->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 16);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_conv_c15_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}
TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_deconv_c15_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_conv_c16_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC16(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}
TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_deconv_c16_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC16(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_fc_c15_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "FullyConnection");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "FullyConnection");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_fc_c16_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "FullyConnection");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC16(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "FullyConnection");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, batchmatmul_double_quant_input) {
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_a1 = std::make_shared<OpDesc>("A1", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "BatchMatMulV2");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {20, 20};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_ND);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a1->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_a1->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_a1 = graph->AddNode(op_desc_a1);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC16(node_0);
    InitQuantOp(node_a);
    InitQuantOp(node_a1);

    OpDescPtr op_desc = node_0->GetOpDesc();
    auto input_i = op_desc->GetInputDesc(0);
    ge::GeShape shape001 = input_i.GetShape();
    FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a1->GetOutDataAnchor(0), node_b->GetInDataAnchor(1));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_pattern_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim_quant = {KERNEL_NUM, 20, 2, 2};
    GeShape shape_quant(dim_quant);
    GeTensorDesc quant_desc(shape_quant, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(quant_desc);
    op_desc_a->AddInputDesc(quant_desc);
    op_desc_a->AddOutputDesc(quant_desc);
    op_desc_b->AddInputDesc(quant_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(quant_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(quant_desc);
    op_desc_b->AddOutputDesc(quant_desc);
    op_desc_c->AddInputDesc(quant_desc);
    op_desc_c->AddOutputDesc(quant_desc);
    op_desc_d->AddInputDesc(quant_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);



    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);



     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
    NodePtr relu = dequant->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_deconv_pattern_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);



    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);



     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
    NodePtr relu = dequant->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_pattern_without_relu_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    //OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    //op_desc_c->AddOutputDesc(out_desc);
    //op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    //NodePtr node_d = graph->AddNode(op_desc_d);



    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);



     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    //GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    BatchMatmulV2QuantProcessFusionPass pass8;
    PoolingQuantProcessFusionPass pass7;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 11);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
    //NodePtr relu = dequant->GetOutAllNodes().at(0);
    //EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_Fully_connection_bias_optimize_pattern_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "FullyConnection");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitInnerProductOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);

     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_Fully_connection_bias_optimize_pattern_without_relu_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "FullyConnection");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    //OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    //op_desc_c->AddOutputDesc(out_desc);
    //op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    //NodePtr node_d = graph->AddNode(op_desc_d);



    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitInnerProductOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);



     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    //GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 11);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "FullyConnection");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_conv_c15_without_bias_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim(4, 4);
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOpWithoutBias(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 7);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_rollback_pattern_fc_c15_without_bias_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "FullyConnection");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 15, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC15(node_0);
    InitQuantOp(node_a);
    InitConvOpWithoutBias(*graph, node_b, 0);
    InitDequantOp(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_rollback");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_rollback");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 7);
    //unsetenv("DUMP_GE_GRAPH");
    NodePtr cube = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "FullyConnection");
    NodePtr relu = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass,
       quant_bias_optimize_pattern_success_v200_with_enter_insubgraph) {
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
  OpDescPtr op_desc_1 = std::make_shared<OpDesc>("data1", DATA_TYPE);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");
  OpDescPtr op_desc_e = std::make_shared<OpDesc>("E", "Enter");

  // add descriptor
  vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_1->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  // weight input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  // bias input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_e->AddInputDesc(out_desc);
  op_desc_e->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_1 = graph->AddNode(op_desc_1);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);
  NodePtr node_e = graph->AddNode(op_desc_e);
  InitInputOpC20(node_0);
  InitQuantOp(node_a);
  InitConvOp(*graph, node_b, 0);
  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_1->GetOutDataAnchor(0), node_e->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_e->GetOutDataAnchor(0), node_c->GetInDataAnchor(1));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

  // set parent graph
  ComputeGraphPtr parent_graph = std::make_shared<ComputeGraph>("parent");
  OpDescPtr op_desc_const = std::make_shared<OpDesc>("const", CONST);
  OpDescPtr op_desc_case = std::make_shared<OpDesc>("case", "Case");
  op_desc_const->AddOutputDesc(out_desc);
  op_desc_case->AddInputDesc(out_desc);
  NodePtr node_const = parent_graph->AddNode(op_desc_const);
  NodePtr node_case = parent_graph->AddNode(op_desc_case);
  GraphUtils::AddEdge(node_const->GetOutDataAnchor(0), node_case->GetInDataAnchor(0));
  graph->SetParentNode(node_case);
  graph->SetParentGraph(parent_graph);
  AttrUtils::SetInt(node_1->GetOpDesc(), ge::ATTR_NAME_PARENT_NODE_INDEX, 0);
  InitDequantOpBiasSub(node_const);

  // GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
  //执行融合
  AvgPoolQuantProcessFusionPass pass1;
  Conv2DQuantProcessFusionPass pass2;
  DeConvQuantProcessFusionPass pass3;
  DWConv2DQuantProcessFusionPass pass4;
  FCQuantProcessFusionPass pass5;
  MatmulV2QuantProcessFusionPass pass6;
  PoolingQuantProcessFusionPass pass7;
  BatchMatmulV2QuantProcessFusionPass pass8;
  vector<GraphPass *> passes = {&pass1, &pass2, &pass3, &pass4,
                                &pass5, &pass6, &pass7, &pass8};
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  // GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

  int32_t op_num = graph->GetDirectNode().size();
  EXPECT_EQ(op_num, 12);
}


TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_pattern_conv_c20_without_bias_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOpWithoutBias(*graph, node_b, 0);
    InitDequantOpBias(node_c);

     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv2D");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_pattern_fc_c20_without_bias_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "FullyConnection");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOpWithoutBias(*graph, node_b, 0);
    InitDequantOpBias(node_c);

     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "FullyConnection");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_pattern_success_v200){
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);



    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);



     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    BatchMatmulV2QuantProcessFusionPass pass8;
    PoolingQuantProcessFusionPass pass7;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, deconv_quant_bias_optimize_pattern_success_v200){
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim = {KERNEL_NUM, 20, 2, 2};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

    op_desc_0->AddOutputDesc(out_desc);
    op_desc_a->AddInputDesc(out_desc);
    op_desc_a->AddOutputDesc(out_desc);
    op_desc_b->AddInputDesc(out_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(out_desc);
    op_desc_b->AddOutputDesc(out_desc);
    op_desc_c->AddInputDesc(out_desc);
    op_desc_c->AddOutputDesc(out_desc);
    op_desc_d->AddInputDesc(out_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);



    //网络初始化
    InitInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConvOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);



     OpDescPtr op_desc = node_0->GetOpDesc();
     auto input_i = op_desc->GetInputDesc(0);
     ge::GeShape shape001 = input_i.GetShape();
     FE_LOGI("Input C shape %d, dim num %d, zxg_test_input_input001.",shape001.GetDim(1), shape001.GetDimNum());

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    //GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    //GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, link_host_node_fail1) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("const", CONST);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "HOSTNODE");

  vector<int64_t> dim(4, 4);
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  // weight input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  // bias input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddOutputDesc(out_desc);

  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  ge::GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_b->GetInDataAnchor(1));
  ge::GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_d->GetInDataAnchor(1));

  PatternNodes patternNodes = {node_b, node_c, node_a, node_0, nullptr};
  Conv2DQuantProcessFusionPass pass;
  Status status = pass.LinkHostOpEdge(patternNodes, node_d, 1, 1);
  EXPECT_EQ(FAILED, status);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, link_host_node_fail2) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("const", CONST);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "HOSTNODE");

  vector<int64_t> dim(4, 4);
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  // weight input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  // bias input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddOutputDesc(out_desc);

  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  ge::GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_b->GetInDataAnchor(2));
  ge::GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_d->GetInDataAnchor(2));

  PatternNodes patternNodes = {node_b, node_c, node_a, node_0, nullptr};
  Conv2DQuantProcessFusionPass pass;
  Status status = pass.LinkHostOpEdge(patternNodes, node_d, 2, 2);
  EXPECT_EQ(FAILED, status);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, link_host_node_fail3) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("const", CONST);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv2D");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "HOSTNODE");

  vector<int64_t> dim(4, 4);
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  // weight input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  // bias input of op_desc_b
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddOutputDesc(out_desc);

  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  ge::GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_b->GetInDataAnchor(1));

  PatternNodes patternNodes = {node_b, node_c, node_a, node_0, nullptr};
  Conv2DQuantProcessFusionPass pass;
  std::vector<ge::NodePtr> fusion_nodes;
  Status status = pass.CreateNewHostCpuOp("rollback", patternNodes, *graph, 1, fusion_nodes);
  EXPECT_EQ(FAILED, status);
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, cube_get_quant_process_mode) {
  PlatformUtils::Instance().soc_version_ = "Ascend031";
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Pooling");
  vector<int64_t> dim{3, 32, 1, 1};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW, ge::DT_INT4);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  PoolingQuantProcessFusionPass pass1;
  QuantProcessMode quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
  Status status = pass1.GetQuantProcessMode(node_a, node_b, quant_process_mode);
  EXPECT_EQ(quant_process_mode, QuantProcessMode::QUANT_ROLLBACK);
  EXPECT_EQ(fe::SUCCESS, status);
  AvgPoolQuantProcessFusionPass pass2;
  QuantProcessMode quant_process_mode2 = QuantProcessMode::QUANT_UNDIFINED;
  status = pass2.GetQuantProcessMode(node_a, node_b, quant_process_mode2);
  EXPECT_EQ(quant_process_mode2, QuantProcessMode::QUANT_ROLLBACK);
  EXPECT_EQ(fe::SUCCESS, status);
  BatchMatmulV2QuantProcessFusionPass pass3;
  QuantProcessMode quant_process_mode3 = QuantProcessMode::QUANT_UNDIFINED;
  status = pass3.GetQuantProcessMode(node_a, node_b, quant_process_mode3);
  EXPECT_EQ(quant_process_mode3, QuantProcessMode::QUANT_ROLLBACK);
  EXPECT_EQ(fe::SUCCESS, status);
  Conv2DQuantProcessFusionPass pass4;
  QuantProcessMode quant_process_mode4 = QuantProcessMode::QUANT_UNDIFINED;
  status = pass4.GetQuantProcessMode(node_a, node_b, quant_process_mode4);
  EXPECT_EQ(quant_process_mode4, QuantProcessMode::QUANT_ROLLBACK);
  EXPECT_EQ(fe::SUCCESS, status);
  MatmulV2QuantProcessFusionPass pass5;
  QuantProcessMode quant_process_mode5 = QuantProcessMode::QUANT_UNDIFINED;
  status = pass5.GetQuantProcessMode(node_a, node_b, quant_process_mode5);
  EXPECT_EQ(quant_process_mode5, QuantProcessMode::QUANT_ROLLBACK);
  EXPECT_EQ(fe::SUCCESS, status);
  PlatformUtils::Instance().soc_version_ = "Ascend310B1";
  PlatformUtils::Instance().soc_version_ = "Ascend031";
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_conv3d_bias_optimize_pattern_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv3D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim_quant = {KERNEL_NUM, 1, 1, 2, 20};
    GeShape shape_quant(dim_quant);
    GeTensorDesc quant_desc(shape_quant, ge::FORMAT_NDHWC);

    op_desc_0->AddOutputDesc(quant_desc);
    op_desc_a->AddInputDesc(quant_desc);
    op_desc_a->AddOutputDesc(quant_desc);
    op_desc_b->AddInputDesc(quant_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(quant_desc);
    op_desc_b->AddOutputDesc(quant_desc);
    op_desc_c->AddInputDesc(quant_desc);
    op_desc_c->AddOutputDesc(quant_desc);
    op_desc_d->AddInputDesc(quant_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);

    //网络初始化
    Init5DInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConv3DOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    // GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    Conv3DQuantProcessFusionPass pass;
    vector<GraphPass*> passes = {&pass};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    // GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 12);
    NodePtr quant = node_0->GetOutAllNodes().at(0);
    EXPECT_EQ(quant->GetType(), "AscendQuant");
    NodePtr cube = quant->GetOutAllNodes().at(0);
    EXPECT_EQ(cube->GetType(), "Conv3D");
    NodePtr dequant = cube->GetOutAllNodes().at(0);
    EXPECT_EQ(dequant->GetType(), "AscendDequant");
    NodePtr relu = dequant->GetOutAllNodes().at(0);
    EXPECT_EQ(relu->GetType(), "Relu");
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_conv3d_quant_rollback_success) {
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    //(void)setenv("DUMP_GE_GRAPH", "2", 2);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", "Data");
    OpDescPtr op_desc_pad = std::make_shared<OpDesc>("pad", "Pad");
    OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
    OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "Conv3D");
    OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
    OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

    //add descriptor
    vector<int64_t> dim_quant = {KERNEL_NUM, 1, 1, 2, 16};
    GeShape shape_quant(dim_quant);
    GeTensorDesc quant_desc(shape_quant, ge::FORMAT_NDHWC);

    op_desc_0->AddOutputDesc(quant_desc);
    op_desc_a->AddInputDesc(quant_desc);
    op_desc_a->AddOutputDesc(quant_desc);
    op_desc_b->AddInputDesc(quant_desc);
    // weight input of op_desc_b
    op_desc_b->AddInputDesc(quant_desc);
    // bias input of op_desc_b
    op_desc_b->AddInputDesc(quant_desc);
    op_desc_b->AddOutputDesc(quant_desc);
    op_desc_c->AddInputDesc(quant_desc);
    op_desc_c->AddOutputDesc(quant_desc);
    op_desc_d->AddInputDesc(quant_desc);
    op_desc_pad->AddInputDesc(quant_desc);
    op_desc_pad->AddOutputDesc(quant_desc);

    //添加Node
    NodePtr node_0 = graph->AddNode(op_desc_0);
    NodePtr node_a = graph->AddNode(op_desc_a);
    NodePtr node_b = graph->AddNode(op_desc_b);
    NodePtr node_c = graph->AddNode(op_desc_c);
    NodePtr node_d = graph->AddNode(op_desc_d);
    NodePtr node_pad = graph->AddNode(op_desc_pad);

    //网络初始化
    Init5DInputOpC20(node_0);
    InitQuantOp(node_a);
    InitConv3DOp(*graph, node_b, 0);
    InitDequantOpBias(node_c);

    //构建边
    GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_pad->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_pad->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
    GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

    // GraphUtils::DumpGEGraphToOnnx(*graph, "before_quant_bias_optimize");
    //执行融合
    Conv3DQuantProcessFusionPass pass;
    vector<GraphPass*> passes = {&pass};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);
    // GraphUtils::DumpGEGraphToOnnx(*graph, "after_quant_bias_optimize");

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 8);
 }

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_matmul_transpose_bias_optimize_pattern_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr data = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", "AscendQuant");
    OpDescPtr weightquant = std::make_shared<OpDesc>("weightquant", "AscendWeightQuant");
    OpDescPtr mm = std::make_shared<OpDesc>("mm", "MatMulV2");
    OpDescPtr dequant = std::make_shared<OpDesc>("dequant", "AscendDequant");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr const2 = std::make_shared<OpDesc>("const2", "Const");
    OpDescPtr const3 = std::make_shared<OpDesc>("const3", "Const");

    //add descriptor
    GeShape shape_x1({2, 3});
    GeTensorDesc x1_desc(shape_x1, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_weight({4, 3});
    GeTensorDesc weight_desc(shape_weight, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_out({2, 4});
    GeTensorDesc out_desc(shape_out, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_offset(std::vector<int64_t>{});
    GeTensorDesc offset_desc(shape_offset, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_deqscale({1});
    GeTensorDesc deqscale_desc(shape_deqscale, ge::FORMAT_NCHW, ge::DT_UINT64);

    GeShape shape_deqout({2, 4});
    GeTensorDesc deqout_desc(shape_deqout, ge::FORMAT_NHWC, ge::DT_FLOAT);

    data->AddOutputDesc(x1_desc);
    quant->AddInputDesc(x1_desc);
    quant->AddOutputDesc(x1_desc);
    weightquant->AddInputDesc(weight_desc);
    weightquant->AddInputDesc(offset_desc);
    weightquant->AddOutputDesc(weight_desc);
    mm->AddInputDesc(x1_desc);
    mm->AddInputDesc(weight_desc);
    mm->AddOutputDesc(out_desc);
    dequant->AddInputDesc(out_desc);
    dequant->AddInputDesc(deqscale_desc);
    dequant->AddOutputDesc(deqout_desc);
    relu->AddInputDesc(deqout_desc);
    relu->AddOutputDesc(deqout_desc);

    const1->AddOutputDesc(weight_desc);
    const2->AddOutputDesc(offset_desc);
    const3->AddOutputDesc(deqscale_desc);

    //添加Node
    NodePtr data_node = graph->AddNode(data);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr weightquant_node = graph->AddNode(weightquant);
    NodePtr mm_node = graph->AddNode(mm);
    NodePtr dequant_node = graph->AddNode(dequant);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr const2_node = graph->AddNode(const2);
    NodePtr const3_node = graph->AddNode(const3);

    //网络初始化
    InitQuantOp(quant_node);

    //构建边
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const2_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(weightquant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(mm_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const3_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));

    ge::AttrUtils::SetBool(mm, "transpose_x2", true);

    FillWeightValue(graph);

    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 11);
    for (auto &node : graph->GetDirectNode()) {
        if (node->GetType() != "QuantBiasOptimization") {
            continue;
        }
        ge::GeTensorDesc bias_cpu_op_tensor = node->GetOpDesc()->GetInputDesc(0);
        std::vector<int64_t> bias_dims = bias_cpu_op_tensor.GetShape().GetDims();
        EXPECT_EQ(bias_dims.size(), 1);
        EXPECT_EQ(bias_dims.at(0), 4);
        bool weight_transpose = false;
        ge::AttrUtils::GetBool(node->GetOpDesc(), "weight_transpose", weight_transpose);
        EXPECT_EQ(weight_transpose, true);
    }
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_batchmatmul_transpose_bias_optimize_pattern_success){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr data = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", "AscendQuant");
    OpDescPtr weightquant = std::make_shared<OpDesc>("weightquant", "AscendWeightQuant");
    OpDescPtr mm = std::make_shared<OpDesc>("bmm", "BatchMatMulV2");
    OpDescPtr dequant = std::make_shared<OpDesc>("dequant", "AscendDequant");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr const2 = std::make_shared<OpDesc>("const2", "Const");
    OpDescPtr const3 = std::make_shared<OpDesc>("const3", "Const");

    //add descriptor
    GeShape shape_x1({2, 3});
    GeTensorDesc x1_desc(shape_x1, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_weight({4, 3});
    GeTensorDesc weight_desc(shape_weight, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_out({2, 4});
    GeTensorDesc out_desc(shape_out, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_offset(std::vector<int64_t>{});
    GeTensorDesc offset_desc(shape_offset, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_deqscale({1});
    GeTensorDesc deqscale_desc(shape_deqscale, ge::FORMAT_NCHW, ge::DT_UINT64);

    GeShape shape_deqout({2, 4});
    GeTensorDesc deqout_desc(shape_deqout, ge::FORMAT_NHWC, ge::DT_FLOAT);

    data->AddOutputDesc(x1_desc);
    quant->AddInputDesc(x1_desc);
    quant->AddOutputDesc(x1_desc);
    weightquant->AddInputDesc(weight_desc);
    weightquant->AddInputDesc(offset_desc);
    weightquant->AddOutputDesc(weight_desc);
    mm->AddInputDesc(x1_desc);
    mm->AddInputDesc(weight_desc);
    mm->AddOutputDesc(out_desc);
    dequant->AddInputDesc(out_desc);
    dequant->AddInputDesc(deqscale_desc);
    dequant->AddOutputDesc(deqout_desc);
    relu->AddInputDesc(deqout_desc);
    relu->AddOutputDesc(deqout_desc);

    const1->AddOutputDesc(weight_desc);
    const2->AddOutputDesc(offset_desc);
    const3->AddOutputDesc(deqscale_desc);

    //添加Node
    NodePtr data_node = graph->AddNode(data);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr weightquant_node = graph->AddNode(weightquant);
    NodePtr mm_node = graph->AddNode(mm);
    NodePtr dequant_node = graph->AddNode(dequant);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr const2_node = graph->AddNode(const2);
    NodePtr const3_node = graph->AddNode(const3);

    //网络初始化
    InitQuantOp(quant_node);

    //构建边
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const2_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(weightquant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(mm_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const3_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));

    ge::AttrUtils::SetBool(mm, "adj_x2", true);

    FillWeightValue(graph);

    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 11);
    for (auto &node : graph->GetDirectNode()) {
        if (node->GetType() != "QuantBiasOptimization") {
            continue;
        }
        ge::GeTensorDesc bias_cpu_op_tensor = node->GetOpDesc()->GetInputDesc(0);
        std::vector<int64_t> bias_dims = bias_cpu_op_tensor.GetShape().GetDims();
        EXPECT_EQ(bias_dims.size(), 1);
        EXPECT_EQ(bias_dims.at(0), 4);
        bool weight_transpose = false;
        ge::AttrUtils::GetBool(node->GetOpDesc(), "weight_transpose", weight_transpose);
        EXPECT_EQ(weight_transpose, true);
    }
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, batchmatmul_optimize_with_batch){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr data = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", "AscendQuant");
    OpDescPtr mm = std::make_shared<OpDesc>("bmm", "BatchMatMulV2");
    OpDescPtr dequant = std::make_shared<OpDesc>("dequant", "AscendDequant");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr const2 = std::make_shared<OpDesc>("const2", "Const");

    //add descriptor
    GeShape shape1({2, 8, 16});
    GeShape shape2({2, 1, 16});
    GeShape shape3({1});

    GeTensorDesc tensor_desc1(shape1, ge::FORMAT_ND, ge::DT_FLOAT);
    GeTensorDesc tensor_desc2(shape1, ge::FORMAT_ND, ge::DT_INT8);
    GeTensorDesc tensor_desc3(shape1, ge::FORMAT_ND, ge::DT_INT32);
    GeTensorDesc tensor_desc4(shape2, ge::FORMAT_ND, ge::DT_INT8);
    GeTensorDesc tensor_desc5(shape3, ge::FORMAT_ND, ge::DT_UINT64);

    data->AddOutputDesc(tensor_desc1);
    quant->AddInputDesc(tensor_desc1);
    quant->AddOutputDesc(tensor_desc2);
    const1->AddOutputDesc(tensor_desc4);
    mm->AddInputDesc(tensor_desc2);
    mm->AddInputDesc(tensor_desc4);
    mm->AddOutputDesc(tensor_desc3);
    const2->AddOutputDesc(tensor_desc5);
    dequant->AddInputDesc(tensor_desc3);
    dequant->AddInputDesc(tensor_desc5);
    dequant->AddOutputDesc(tensor_desc1);
    relu->AddInputDesc(tensor_desc1);
    relu->AddOutputDesc(tensor_desc1);

    //添加Node
    NodePtr data_node = graph->AddNode(data);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr mm_node = graph->AddNode(mm);
    NodePtr dequant_node = graph->AddNode(dequant);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr const2_node = graph->AddNode(const2);

    //网络初始化
    InitQuantOp(quant_node);

    //构建边
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(mm_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const2_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));

    FillWeightValue(graph);
    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 7);
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);

    op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    for (auto &node : graph->GetDirectNode()) {
        if (node->GetType() != "QuantBiasOptimization") {
            continue;
        }
        ge::GeTensorDesc bias_cpu_op_tensor = node->GetOpDesc()->GetInputDesc(0);
        std::vector<int64_t> bias_dims = bias_cpu_op_tensor.GetShape().GetDims();
        EXPECT_EQ(bias_dims.size(), 2);
        EXPECT_EQ(bias_dims.at(0), 2);
        EXPECT_EQ(bias_dims.at(1), 16);
    }
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, batchmatmul_optimize_with_batch_weight_transpose){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr data = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", "AscendQuant");
    OpDescPtr mm = std::make_shared<OpDesc>("bmm", "BatchMatMulV2");
    OpDescPtr dequant = std::make_shared<OpDesc>("dequant", "AscendDequant");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr const2 = std::make_shared<OpDesc>("const2", "Const");

    //add descriptor
    GeShape shape1({2, 8, 16});
    GeShape shape2({2, 1, 16});
    GeShape shape3({1});

    GeTensorDesc tensor_desc1(shape1, ge::FORMAT_ND, ge::DT_FLOAT);
    GeTensorDesc tensor_desc2(shape1, ge::FORMAT_ND, ge::DT_INT8);
    GeTensorDesc tensor_desc3(shape1, ge::FORMAT_ND, ge::DT_INT32);
    GeTensorDesc tensor_desc4(shape2, ge::FORMAT_ND, ge::DT_INT8);
    GeTensorDesc tensor_desc5(shape3, ge::FORMAT_ND, ge::DT_UINT64);

    data->AddOutputDesc(tensor_desc1);
    quant->AddInputDesc(tensor_desc1);
    quant->AddOutputDesc(tensor_desc2);
    const1->AddOutputDesc(tensor_desc4);
    mm->AddInputDesc(tensor_desc2);
    mm->AddInputDesc(tensor_desc4);
    mm->AddOutputDesc(tensor_desc3);
    const2->AddOutputDesc(tensor_desc5);
    dequant->AddInputDesc(tensor_desc3);
    dequant->AddInputDesc(tensor_desc5);
    dequant->AddOutputDesc(tensor_desc1);
    relu->AddInputDesc(tensor_desc1);
    relu->AddOutputDesc(tensor_desc1);

    //添加Node
    NodePtr data_node = graph->AddNode(data);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr mm_node = graph->AddNode(mm);
    NodePtr dequant_node = graph->AddNode(dequant);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr const2_node = graph->AddNode(const2);

    //网络初始化
    InitQuantOp(quant_node);

    //构建边
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(mm_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const2_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));

    ge::AttrUtils::SetBool(mm, "adj_x2", true);

    FillWeightValue(graph);
    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 7);
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);

    op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 9);
    for (auto &node : graph->GetDirectNode()) {
        if (node->GetType() != "QuantBiasOptimization") {
            continue;
        }
        ge::GeTensorDesc bias_cpu_op_tensor = node->GetOpDesc()->GetInputDesc(0);
        std::vector<int64_t> bias_dims = bias_cpu_op_tensor.GetShape().GetDims();
        EXPECT_EQ(bias_dims.size(), 2);
        EXPECT_EQ(bias_dims.at(0), 2);
        EXPECT_EQ(bias_dims.at(1), 1);
        bool weight_transpose = false;
        ge::AttrUtils::GetBool(node->GetOpDesc(), "weight_transpose", weight_transpose);
        EXPECT_EQ(weight_transpose, true);
    }
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_switch_fusion_pass_case1){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr data = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", "AscendQuant");
    OpDescPtr weightquant = std::make_shared<OpDesc>("weightquant", "AscendWeightQuant");
    OpDescPtr mm = std::make_shared<OpDesc>("mm", "MatMulV2");
    OpDescPtr dequant = std::make_shared<OpDesc>("dequant", "AscendDequant");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr const2 = std::make_shared<OpDesc>("const2", "Const");
    OpDescPtr const3 = std::make_shared<OpDesc>("const3", "Const");

    //add descriptor
    GeShape shape_x1({2, 3});
    GeTensorDesc x1_desc(shape_x1, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_weight({3, 4});
    GeTensorDesc weight_desc(shape_weight, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_out({2, 4});
    GeTensorDesc out_desc(shape_out, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_offset(std::vector<int64_t>{});
    GeTensorDesc offset_desc(shape_offset, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_deqscale({1});
    GeTensorDesc deqscale_desc(shape_deqscale, ge::FORMAT_NCHW, ge::DT_UINT64);

    GeShape shape_deqout({2, 4});
    GeTensorDesc deqout_desc(shape_deqout, ge::FORMAT_NHWC, ge::DT_FLOAT);

    data->AddOutputDesc(x1_desc);
    quant->AddInputDesc(x1_desc);
    quant->AddOutputDesc(x1_desc);
    weightquant->AddInputDesc(weight_desc);
    weightquant->AddInputDesc(offset_desc);
    weightquant->AddOutputDesc(weight_desc);
    mm->AddInputDesc(x1_desc);
    mm->AddInputDesc(weight_desc);
    mm->AddOutputDesc(out_desc);
    dequant->AddInputDesc(out_desc);
    dequant->AddInputDesc(deqscale_desc);
    dequant->AddOutputDesc(deqout_desc);
    relu->AddInputDesc(deqout_desc);
    relu->AddOutputDesc(deqout_desc);

    const1->AddOutputDesc(weight_desc);
    const2->AddOutputDesc(offset_desc);
    const3->AddOutputDesc(deqscale_desc);

    //添加Node
    NodePtr data_node = graph->AddNode(data);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr weightquant_node = graph->AddNode(weightquant);
    NodePtr mm_node = graph->AddNode(mm);
    NodePtr dequant_node = graph->AddNode(dequant);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr const2_node = graph->AddNode(const2);
    NodePtr const3_node = graph->AddNode(const3);

    //网络初始化
    InitQuantOp(quant_node);

    //构建边
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const2_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(weightquant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(mm_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const3_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    FillWeightValue(graph);

    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    QuantBiasOptimizeSwitchFusionPass pass9;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8, &pass9};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 11);
    for (auto &node : graph->GetDirectNode()) {
        if (node->GetType() != "QuantBiasOptimization") {
            continue;
        }
        ge::GeTensorDesc bias_cpu_op_tensor = node->GetOpDesc()->GetInputDesc(0);
        std::vector<int64_t> bias_dims = bias_cpu_op_tensor.GetShape().GetDims();
        bool quant_bias_optimize_switch = true;
        ge::AttrUtils::GetBool(node->GetOpDesc(), "quant_bias_optimize_switch", quant_bias_optimize_switch);
        EXPECT_EQ(quant_bias_optimize_switch, true);
    }
}

TEST_F(STEST_quant_rollback_bias_optimize_fusion_pass, quant_bias_optimize_switch_fusion_pass_case2){
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    //创建待融合网络
    OpDescPtr data = std::make_shared<OpDesc>("data", DATA_TYPE);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", "AscendQuant");
    OpDescPtr weightquant = std::make_shared<OpDesc>("weightquant", "AscendWeightQuant");
    OpDescPtr mm = std::make_shared<OpDesc>("mm", "MatMulV2");
    OpDescPtr dequant = std::make_shared<OpDesc>("dequant", "AscendDequant");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr const2 = std::make_shared<OpDesc>("const2", "Const");
    OpDescPtr const3 = std::make_shared<OpDesc>("const3", "Const");

    //add descriptor
    GeShape shape_x1({2, 3});
    GeTensorDesc x1_desc(shape_x1, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_weight({3, 4});
    GeTensorDesc weight_desc(shape_weight, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_out({2, 4});
    GeTensorDesc out_desc(shape_out, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_offset(std::vector<int64_t>{});
    GeTensorDesc offset_desc(shape_offset, ge::FORMAT_ND, ge::DT_INT8);

    GeShape shape_deqscale({1});
    GeTensorDesc deqscale_desc(shape_deqscale, ge::FORMAT_NCHW, ge::DT_UINT64);

    GeShape shape_deqout({2, 4});
    GeTensorDesc deqout_desc(shape_deqout, ge::FORMAT_NHWC, ge::DT_FLOAT);

    data->AddOutputDesc(x1_desc);
    quant->AddInputDesc(x1_desc);
    quant->AddOutputDesc(x1_desc);
    weightquant->AddInputDesc(weight_desc);
    weightquant->AddInputDesc(offset_desc);
    weightquant->AddOutputDesc(weight_desc);
    mm->AddInputDesc(x1_desc);
    mm->AddInputDesc(weight_desc);
    mm->AddOutputDesc(out_desc);
    dequant->AddInputDesc(out_desc);
    dequant->AddInputDesc(deqscale_desc);
    dequant->AddOutputDesc(deqout_desc);
    relu->AddInputDesc(deqout_desc);
    relu->AddOutputDesc(deqout_desc);

    const1->AddOutputDesc(weight_desc);
    const2->AddOutputDesc(offset_desc);
    const3->AddOutputDesc(deqscale_desc);

    //添加Node
    NodePtr data_node = graph->AddNode(data);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr weightquant_node = graph->AddNode(weightquant);
    NodePtr mm_node = graph->AddNode(mm);
    NodePtr dequant_node = graph->AddNode(dequant);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr const2_node = graph->AddNode(const2);
    NodePtr const3_node = graph->AddNode(const3);

    //网络初始化
    InitQuantOp(quant_node);

    //构建边
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const2_node->GetOutDataAnchor(0), weightquant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(weightquant_node->GetOutDataAnchor(0), mm_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(mm_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const3_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    FillWeightValue(graph);

    EXPECT_EQ(Configuration::Instance(AI_CORE_NAME).IsEnableQuantBiasOptimize(), true);
    Configuration::Instance(AI_CORE_NAME).config_param_vec_[static_cast<size_t>(CONFIG_PARAM::QuantBiasOptimize)] = 0;
    EXPECT_EQ(Configuration::Instance(AI_CORE_NAME).IsEnableQuantBiasOptimize(), false);
    //执行融合
    AvgPoolQuantProcessFusionPass pass1;
    Conv2DQuantProcessFusionPass pass2;
    DeConvQuantProcessFusionPass pass3;
    DWConv2DQuantProcessFusionPass pass4;
    FCQuantProcessFusionPass pass5;
    MatmulV2QuantProcessFusionPass pass6;
    PoolingQuantProcessFusionPass pass7;
    BatchMatmulV2QuantProcessFusionPass pass8;
    QuantBiasOptimizeSwitchFusionPass pass9;
    vector<GraphPass*> passes = {&pass1, &pass2, &pass3, &pass4, &pass5, &pass6, &pass7, &pass8, &pass9};
    Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
    EXPECT_EQ(fe::SUCCESS, status);

    int32_t op_num = graph->GetDirectNode().size();
    EXPECT_EQ(op_num, 11);
    for (auto &node : graph->GetDirectNode()) {
        if (node->GetType() != "QuantBiasOptimization") {
            continue;
        }
        ge::GeTensorDesc bias_cpu_op_tensor = node->GetOpDesc()->GetInputDesc(0);
        std::vector<int64_t> bias_dims = bias_cpu_op_tensor.GetShape().GetDims();
        bool quant_bias_optimize_switch = true;
        ge::AttrUtils::GetBool(node->GetOpDesc(), "quant_bias_optimize_switch", quant_bias_optimize_switch);
        EXPECT_EQ(quant_bias_optimize_switch, false);
    }
    Configuration::Instance(AI_CORE_NAME).config_param_vec_[static_cast<size_t>(CONFIG_PARAM::QuantBiasOptimize)] = 1;
    EXPECT_EQ(Configuration::Instance(AI_CORE_NAME).IsEnableQuantBiasOptimize(), true);
}
}

