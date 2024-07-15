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
#include "ffts_llt_utils.h"
#define private public
#define protected public
#include "common/sgt_slice_type.h"
#include "common/aicore_util_constants.h"
#include "inc/ffts_log.h"
#include "inc/ffts_type.h"
#include "task_builder/mode/data_task_builder.h"
#include "optimizer/cache_optimizer/cache_manager.h"
#include "inc/ffts_configuration.h"

#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"

#include "../../../graph_constructor/graph_constructor.h"
using namespace std;
using namespace ffts;
using namespace ge;

class FftsPlusDataContextNewAlgSt : public testing::Test {
 protected:

  void SetUp() {
    Configuration &config = Configuration::Instance();
    config.is_init_ = false;
    config.lib_path_ = GetCodeDir() + "/test/engines/fftseng/config/";
    config.LoadConfigFile();
    config.InitCMOThreshold();
    EXPECT_EQ(config.GetInnerCmoNodeDistTh(), 100);
  }

  void TearDown() {

  }

  void SetAttr(GraphConstructor &test) {
    test.Attr("alxslice0", kContextId, 0);
    test.Attr("alxslice0", FE_IMPLY_TYPE, 6);
    test.Attr("alxslice0", ge::ATTR_NAME_THREAD_SCOPE_ID, 1);
    test.Attr("alxslice0", "_backward", false);

    test.Attr("alxslice1", kContextId, 0);
    test.Attr("alxslice1", FE_IMPLY_TYPE, 6);
    test.Attr("alxslice1", ge::ATTR_NAME_THREAD_SCOPE_ID, 1);

    test.Attr("blxslice0", kContextId, 0);
    test.Attr("blxslice0", FE_IMPLY_TYPE, 6);
    test.Attr("blxslice0", ge::ATTR_NAME_THREAD_SCOPE_ID, 1);
    test.Attr("blxslice0", "_backward", true);

    test.Attr("blxslice1", kContextId, 0);
    test.Attr("blxslice1", FE_IMPLY_TYPE, 6);
    test.Attr("blxslice1", ge::ATTR_NAME_THREAD_SCOPE_ID, 1);
    test.Attr("blxslice1", "_backward", false);

    test.Attr("pc", ge::ATTR_NAME_THREAD_SCOPE_ID, 1);
  }

  void SetEngineName(ComputeGraphPtr &graph) {
    for (auto &node : graph->GetAllNodes()) {
      node->GetOpDesc()->SetOpEngineName(fe::AI_CORE_NAME);
    }
  }

  /* a will do the writeback or invalidate operation */
  void CreateGraph04TwoThread(ComputeGraphPtr &graph, const ge::GeShape &shape,
                              const string &input_type, bool sgt_info = true) {
    graph = std::make_shared<ComputeGraph>("test");
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, ge::DT_FLOAT16, shape);
    test.AddOpDesc("alxslice0", "A", 1, 1)
        .AddOpDesc("alxslice1", "A", 1, 1)
        .AddOpDesc("blxslice0", "B", 1, 1)
        .AddOpDesc("blxslice1", "B", 1, 1)
        .AddOpDesc("pc", "PhonyConcat", 2, 1)
        .AddOpDesc("input0", input_type, 1, 1)
        .AddOpDesc("input1", input_type, 1, 1)
        .SetInput("alxslice0:0", "input0:0")
        .SetInput("alxslice1:0", "input1:0")
        .SetInput("blxslice0:0", "alxslice0:0")
        .SetInput("blxslice1:0", "alxslice1:0")
        .SetInput("pc:0", "blxslice0:0")
        .SetInput("pc:1", "blxslice1:0")
        .SetInput("NetOutput:0", "pc:0");
    if (sgt_info) {
      for (auto &node : graph->GetAllNodes()) {
        for (auto &input_desc : node->GetOpDesc()->GetAllInputsDescPtr()) {
          ge::TensorUtils::SetSize(*input_desc, input_desc->GetShape().GetShapeSize());
        }
        for (auto &output_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
          ge::TensorUtils::SetSize(*output_desc, output_desc->GetShape().GetShapeSize());
        }

        if (node->GetName() == "alxslice0" || node->GetName() == "blxslice0") {
          ffts::ThreadSliceMapPtr slice_info_ptr0 = std::make_shared<ThreadSliceMap>();
          slice_info_ptr0->thread_id = 0;
          (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr0);
        }

        if (node->GetName() == "alxslice1" || node->GetName() == "blxslice1") {
          ffts::ThreadSliceMapPtr slice_info_ptr1 = std::make_shared<ThreadSliceMap>();
          slice_info_ptr1->thread_id = 1;
          (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr1);
        }
      }
    }

    SetAttr(test);
    SetEngineName(graph);
  }

  void CreateGraphFusionInvalid(ComputeGraphPtr &graph, const ge::GeShape &shape,
                              const string &input_type, bool sgt_info = true) {
    graph = std::make_shared<ComputeGraph>("test");
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, ge::DT_FLOAT16, shape);
    test.AddOpDesc("alxslice0", "A", 1, 1)
        .AddOpDesc("alxslice1", "A", 1, 1)
        .AddOpDesc("conv", "conv", 1, 1)
        .AddOpDesc("pc", "PhonyConcat", 2, 1)
        .AddOpDesc("input0", input_type, 1, 1)
        .AddOpDesc("input1", input_type, 1, 1)
        .SetInput("alxslice0:0", "input0:0")
        .SetInput("alxslice1:0", "input1:0")
        .SetInput("pc:0", "alxslice0:0")
        .SetInput("pc:1", "alxslice1:0")
        .SetInput("conv:0", "pc:0")
        .SetInput("NetOutput:0", "conv:0");
    if (sgt_info) {
      for (auto &node : graph->GetAllNodes()) {
        for (auto &input_desc : node->GetOpDesc()->GetAllInputsDescPtr()) {
          ge::TensorUtils::SetSize(*input_desc, input_desc->GetShape().GetShapeSize());
        }
        for (auto &output_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
          ge::TensorUtils::SetSize(*output_desc, output_desc->GetShape().GetShapeSize());
        }

        if (node->GetName() == "alxslice0" || node->GetName() == "alxslice1"
            || node->GetName() == "pc" || node->GetName() == "conv") {
          ffts::ThreadSliceMapPtr slice_info_ptr0 = std::make_shared<ThreadSliceMap>();
          slice_info_ptr0->thread_id = 0;
          (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr0);
        }
        if (node->GetName() == "pc") {
          ge::AttrUtils::SetBool(node->GetOpDesc(), ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
        }
      }
    }

    SetAttr(test);
    SetEngineName(graph);
  }
  /* a will do the writeback or invalidate operation */
  void CreateGraph04TwoThreadMultiOutput(ComputeGraphPtr &graph, const ge::GeShape &shape,
                                         const string &input_type, bool sgt_info = true) {
    graph = std::make_shared<ComputeGraph>("test");
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, ge::DT_FLOAT16, shape);
    test.AddOpDesc("alxslice0", "A", 1, 2)
        .AddOpDesc("alxslice1", "A", 1, 2)
        .AddOpDesc("blxslice0", "B", 2, 1)
        .AddOpDesc("blxslice1", "B", 2, 1)
        .AddOpDesc("pc", "PhonyConcat", 2, 1)
        .AddOpDesc("input0", input_type, 1, 1)
        .AddOpDesc("input1", input_type, 1, 1)
        .SetInput("alxslice0:0", "input0:0")
        .SetInput("alxslice1:0", "input1:0")
        .SetInput("blxslice0:0", "alxslice0:0")
        .SetInput("blxslice1:0", "alxslice1:0")

        .SetInput("blxslice0:1", "alxslice0:1")
        .SetInput("blxslice1:1", "alxslice1:1")
        .SetInput("pc:0", "blxslice0:0")
        .SetInput("pc:1", "blxslice1:0")
        .SetInput("NetOutput:0", "pc:0");
    if (sgt_info) {
      for (auto &node : graph->GetAllNodes()) {
        for (auto &input_desc : node->GetOpDesc()->GetAllInputsDescPtr()) {
          ge::TensorUtils::SetSize(*input_desc, input_desc->GetShape().GetShapeSize());
        }
        for (auto &output_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
          ge::TensorUtils::SetSize(*output_desc, output_desc->GetShape().GetShapeSize());
        }
        if (node->GetName() == "alxslice0" || node->GetName() == "blxslice0") {
          ffts::ThreadSliceMapPtr slice_info_ptr0 = std::make_shared<ThreadSliceMap>();
          slice_info_ptr0->thread_id = 0;
          (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr0);
        }

        if (node->GetName() == "alxslice1" || node->GetName() == "blxslice1") {
          ffts::ThreadSliceMapPtr slice_info_ptr1 = std::make_shared<ThreadSliceMap>();
          slice_info_ptr1->thread_id = 1;
          (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr1);
        }
      }
    }

    SetAttr(test);
    SetEngineName(graph);
  }

  /* a will do the writeback or invalidate operation */
  void CreateGraph04TwoThreadConstMultiRef(ComputeGraphPtr &graph, const ge::GeShape &shape) {
    graph = std::make_shared<ComputeGraph>("test");
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, ge::DT_FLOAT16, shape);
    test.AddOpDesc("alxslice0", "A", 2, 1)
        .AddOpDesc("alxslice1", "A", 2, 1)
        .AddOpDesc("blxslice0", "B", 1, 1)
        .AddOpDesc("blxslice1", "B", 1, 1)
        .AddOpDesc("pc", "PhonyConcat", 2, 1)
        .AddOpDesc("const0", "Const", 1, 1)
        .AddOpDesc("const1", "Const", 1, 1)

        .SetInput("alxslice0:0", "const0:0")
        .SetInput("alxslice0:1", "const1:0")

        .SetInput("alxslice1:0", "const1:0")
        .SetInput("alxslice1:1", "const0:0")

        .SetInput("blxslice0:0", "alxslice0:0")
        .SetInput("blxslice1:0", "alxslice1:0")
        .SetInput("pc:0", "blxslice0:0")
        .SetInput("pc:1", "blxslice1:0")
        .SetInput("NetOutput:0", "pc:0");

    for (auto &node : graph->GetAllNodes()) {
      for (auto &input_desc : node->GetOpDesc()->GetAllInputsDescPtr()) {
        ge::TensorUtils::SetSize(*input_desc, input_desc->GetShape().GetShapeSize());
      }
      for (auto &output_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
        ge::TensorUtils::SetSize(*output_desc, output_desc->GetShape().GetShapeSize());
      }
      if (node->GetName() == "alxslice0" || node->GetName() == "blxslice0") {
        ffts::ThreadSliceMapPtr slice_info_ptr0 = std::make_shared<ThreadSliceMap>();
        slice_info_ptr0->thread_id = 0;
        (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr0);
      }

      if (node->GetName() == "alxslice1" || node->GetName() == "blxslice1") {
        ffts::ThreadSliceMapPtr slice_info_ptr1 = std::make_shared<ThreadSliceMap>();
        slice_info_ptr1->thread_id = 1;
        (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr1);
      }
    }
    SetAttr(test);
    SetEngineName(graph);
  }
};

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_no_sgt_info_const_input) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraph04TwoThread(graph, shape, "Const", false);
  GraphConstructor::DumpGraph(graph);
  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_no_sgt_info_data_input) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraph04TwoThread(graph, shape, "Data", false);
  GraphConstructor::DumpGraph(graph);
  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_has_sgt_info_const_input) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraph04TwoThread(graph, shape, "const");

  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}


TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_has_sgt_info_const_input_multi_output) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraph04TwoThreadMultiOutput(graph, shape, "const");

  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 3);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 3);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 3);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_has_sgt_info_data_input) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraph04TwoThread(graph, shape, "data");

  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_thread_id_0_prefetch) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraph04TwoThread(graph, shape, "const");
  GraphConstructor::DumpGraph(graph);
  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_large_size) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 3300});
  CreateGraph04TwoThread(graph, shape, "const");
  GraphConstructor::DumpGraph(graph);
  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 1);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_less_size_input_const_multiref) {

  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({1, 1, 1, 2});
  CreateGraph04TwoThreadConstMultiRef(graph, shape);
  GraphConstructor::DumpGraph(graph);
  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 3);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_less_size_input_const_with_thread_id_multiref) {

  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({1, 1, 1, 2});
  CreateGraph04TwoThreadConstMultiRef(graph, shape);
  GraphConstructor::DumpGraph(graph);

  CacheManager cm;
  cm.SetCacheOperation(*graph);

  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 3);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "alxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 0);
      EXPECT_EQ(invalidate_bm, 1);
    }

    if (node->GetName() == "blxslice0") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }

    if (node->GetName() == "blxslice1") {
      uint64_t prefetch_enable_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kPrefetchEnableBm, prefetch_enable_bm);
      EXPECT_EQ(prefetch_enable_bm, 0);

      uint64_t write_back_bm = 0;
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(write_back_bm, 1);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}

TEST_F(FftsPlusDataContextNewAlgSt, write_back_new_alg_has_sgt_info_fusion_invalid) {
  ge::NodePtr a;
  vector<uint32_t> axes = {0};
  ComputeGraphPtr graph;
  auto shape = GeShape({288, 8, 24, 33});
  CreateGraphFusionInvalid(graph, shape, "const");

  CacheManager cm;
  cm.SetCacheOperation(*graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "alxslice0") {
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(invalidate_bm, 1);
    }
    if (node->GetName() == "alxslice1") {
      uint64_t invalidate_bm = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
      EXPECT_EQ(invalidate_bm, 0);
    }
  }
}
