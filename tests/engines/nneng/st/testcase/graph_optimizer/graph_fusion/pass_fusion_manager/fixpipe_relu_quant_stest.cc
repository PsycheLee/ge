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
#include <string>
#include "easy_graph/graph/box.h"
#include "easy_graph/graph/node.h"
#include "easy_graph/builder/graph_dsl.h"
#include "easy_graph/builder/box_builder.h"
#include "easy_graph/layout/graph_layout.h"
#include "easy_graph/layout/engines/graph_easy/graph_easy_option.h"
#include "easy_graph/layout/engines/graph_easy/graph_easy_executor.h"
#include "graph/graph.h"
#include "graph/compute_graph.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/op_desc/op_desc_cfg_box.h"
#include "ge_graph_dsl/op_desc/op_desc_node_builder.h"
#define protected public
#define private public
#include "pass_manager.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "common/util/op_info_util.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_common.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_relu_quant_pass.h"
#include "platform/platform_info.h"
#undef protected
#undef private
USING_GE_NS
using namespace fe;

class FixPipeReluQuantST : public testing::Test {
 private:
  EG_NS::GraphEasyExecutor executor;

 protected:
  static void SetUpTestCase() {
    std::string soc_version = PlatformUtils::Instance().GetSocVersion();
    FE_LOGD("before ReadConfig socversion = %s", soc_version.c_str());
    std::map<std::string, std::string> options;
    options.emplace("ge.socVersion", "Ascend310B1");
    soc_version = "Ascend310B1";
    Configuration::Instance(AI_CORE_NAME).content_map_.clear();
    Configuration::Instance(fe::AI_CORE_NAME).Initialize(options);

    PlatformInfoManager::Instance().opti_compilation_info_.soc_version = soc_version;
    PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(soc_version);
    PlatformUtils::Instance().soc_version_ = soc_version;
    PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V300);
  }
  static void TearDownTestCase() {
  }
  void SetUp() {
    EG_NS::GraphLayout::GetInstance().Config(executor, nullptr);
  }

  void TearDown() {}

  static void DumpTestGraph(ge::ComputeGraphPtr graph) {
    std::cout << "fixpipe_test : graph_name = " << graph->GetName() << std::endl;
    for (const auto &node : graph->GetAllNodes()) {
      std::cout << "fixpipe_test : node name  = " << node->GetName() << " type = " << node->GetType() << std::endl;
      for (const auto &anchor : node->GetAllOutDataAnchors()) {
        for (const auto &peer_in_anchor : anchor->GetPeerInDataAnchors()) {
          if (peer_in_anchor != nullptr && peer_in_anchor->GetOwnerNode() != nullptr) {
            std::cout << "fixpipe_test : node name  = " << node->GetName() << " type = " << node->GetType()
                      << " outdatanode name = " << peer_in_anchor->GetOwnerNode()->GetName()
                      << " type = " << peer_in_anchor->GetOwnerNode()->GetType() << std::endl;
          }
        }
      }
      auto out_control_anchor = node->GetOutControlAnchor();
      if (out_control_anchor != nullptr) {
        for (const auto &peer_in_anchor : out_control_anchor->GetPeerInControlAnchors()) {
          if (peer_in_anchor != nullptr && peer_in_anchor->GetOwnerNode() != nullptr) {
            std::cout << "fixpipe_test : node name  = " << node->GetName() << " type = " << node->GetType()
                      << " outcontrolnode name = " << peer_in_anchor->GetOwnerNode()->GetName()
                      << " type = " << peer_in_anchor->GetOwnerNode()->GetType() << std::endl;
          }
        }
      }
    }
  }
};

TEST_F(FixPipeReluQuantST, conv_relu_quant_01) {
  DEF_GRAPH(g1) { CHAIN(NODE("data1", "DATA")->NODE("Conv", "Conv2D")
                        ->NODE("relu", "Relu")->NODE("quant", "AscendQuant")->NODE("out", "NETOUTPUT")); };

  auto geGraph = ToGeGraph(g1);
  auto computeGraph = ToComputeGraph(g1);
  DumpTestGraph(computeGraph);
  FixPipeReluQuantPass m_testpass;
  bool ret = m_testpass.ReadConfig();
  vector<GraphPass *> passes;
  passes.push_back(&m_testpass);
  Status status = PassManager::Run(*computeGraph, passes);
  std::cout << "fixpipe_test Graph01: after fusion" << std::endl;
  DumpTestGraph(computeGraph);
  EXPECT_EQ(status, fe::SUCCESS);
  EXPECT_EQ(computeGraph->GetAllNodesSize(), 5);
}

TEST_F(FixPipeReluQuantST, conv_relu_quant_02) {
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), true);
  DEF_GRAPH(g1) { CHAIN(NODE("data1", "DATA")->NODE("Conv", "Conv2D")
                        ->NODE("relu", "Relu6")->NODE("quant", "AscendQuant")->NODE("out", "NETOUTPUT"));
                  CHAIN(NODE("relu")->NODE("add", "Add"));
                  CHAIN(NODE("relu")->NODE("quant2", "AscendQuant")->NODE("out"));
  };
  auto geGraph = ToGeGraph(g1);
  auto computeGraph = ToComputeGraph(g1);
  DumpTestGraph(computeGraph);
  auto conv_node = computeGraph->FindNode("Conv");
  FixpipeComm::SetFixpipeAbilityAttr(conv_node->GetOpDesc(), FixpipeAbilityType::SupportMultipleOutput);
  FixPipeReluQuantPass m_testpass;
  bool ret = m_testpass.ReadConfig();
  vector<GraphPass *> passes;
  passes.push_back(&m_testpass);
  Status status = PassManager::Run(*computeGraph, passes);
  std::cout << "fixpipe_test Graph02: after fusion" << std::endl;
  DumpTestGraph(computeGraph);
  EXPECT_EQ(status, fe::SUCCESS);
  EXPECT_EQ(computeGraph->GetAllNodesSize(), 7);
}

TEST_F(FixPipeReluQuantST, conv_relu_quant_03) {
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), true);
  DEF_GRAPH(g1) { CHAIN(NODE("data1", "DATA")->NODE("Conv", "Conv2D")
                        ->NODE("relu", "LeakyRelu")->NODE("quant", "AscendQuant")->NODE("out", "NETOUTPUT"));
                  CHAIN(NODE("relu")->NODE("add", "Add"));
                  CHAIN(NODE("relu")->NODE("quant2", "AscendQuant")->NODE("out"));
  };

  auto geGraph = ToGeGraph(g1);
  ge::ComputeGraphPtr computeGraph = ToComputeGraph(g1);
  for (auto node : computeGraph->GetDirectNode()) {
    if (node->GetName() == "quant2") {
      ge::AttrUtils::SetFloat(node->GetOpDesc(), "scale", -2);
    }
    if (node->GetName() == "Conv") {
      FixpipeComm::SetFixpipeAbilityAttr(node->GetOpDesc(), FixpipeAbilityType::SupportMultipleOutput);
    }
  }
  DumpTestGraph(computeGraph);
  FixPipeReluQuantPass m_testpass;
  bool ret = m_testpass.ReadConfig();
  vector<GraphPass *> passes;
  passes.push_back(&m_testpass);
  Status status = PassManager::Run(*computeGraph, passes);
  std::cout << "fixpipe_test Graph03: after fusion" << std::endl;
  DumpTestGraph(computeGraph);
  EXPECT_EQ(status, fe::SUCCESS);
  EXPECT_EQ(computeGraph->GetAllNodesSize(), 8);
}

TEST_F(FixPipeReluQuantST, conv_relu_quant_04) {
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), true);
  int64_t flag = PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::FixpipeSupportMultiOutput)];
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::FixpipeSupportMultiOutput)] = 0;
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), false);
  DEF_GRAPH(g1) { CHAIN(NODE("data1", "DATA")->NODE("Conv", "Conv2D")
                        ->NODE("relu", "Relu6")->NODE("quant", "AscendQuant")->NODE("out", "NETOUTPUT"));
                  CHAIN(NODE("relu")->NODE("add", "Add"));
                  CHAIN(NODE("relu")->NODE("quant2", "AscendQuant")->NODE("out"));
  };

  auto geGraph = ToGeGraph(g1);
  auto computeGraph = ToComputeGraph(g1);
  DumpTestGraph(computeGraph);
  FixPipeReluQuantPass m_testpass;
  bool ret = m_testpass.ReadConfig();
  vector<GraphPass *> passes;
  passes.push_back(&m_testpass);
  Status status = PassManager::Run(*computeGraph, passes);
  std::cout << "fixpipe_test Graph02: after fusion" << std::endl;
  DumpTestGraph(computeGraph);
  EXPECT_EQ(status, fe::NOT_CHANGED);
  EXPECT_EQ(computeGraph->GetAllNodesSize(), 7);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::FixpipeSupportMultiOutput)] = flag;
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), true);
}

TEST_F(FixPipeReluQuantST, conv_relu_quant_05) {
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), true);
  int64_t flag = PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::FixpipeSupportMultiOutput)];
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::FixpipeSupportMultiOutput)] = 0;
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), false);
  DEF_GRAPH(g1) { CHAIN(NODE("data1", "DATA")->NODE("Conv", "Conv2D")
                        ->NODE("relu", "LeakyRelu")->NODE("quant", "AscendQuant")->NODE("out", "NETOUTPUT"));
                  CHAIN(NODE("relu")->NODE("add", "Add"));
                  CHAIN(NODE("relu")->NODE("quant2", "AscendQuant")->NODE("out"));
  };

  auto geGraph = ToGeGraph(g1);
  ge::ComputeGraphPtr computeGraph = ToComputeGraph(g1);
  for (auto node : computeGraph->GetDirectNode()) {
    if (node->GetName() == "quant2") {
      ge::AttrUtils::SetFloat(node->GetOpDesc(), "scale", -2);
    }
  }
  DumpTestGraph(computeGraph);
  FixPipeReluQuantPass m_testpass;
  bool ret = m_testpass.ReadConfig();
  vector<GraphPass *> passes;
  passes.push_back(&m_testpass);
  Status status = PassManager::Run(*computeGraph, passes);
  std::cout << "fixpipe_test Graph03: after fusion" << std::endl;
  DumpTestGraph(computeGraph);
  EXPECT_EQ(status, fe::NOT_CHANGED);
  EXPECT_EQ(computeGraph->GetAllNodesSize(), 7);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::FixpipeSupportMultiOutput)] = flag;
  EXPECT_EQ(PlatformUtils::Instance().IsFixpipeSupportMultiOutput(), true);
}
