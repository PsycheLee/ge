/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <memory>
#include "ge_graph_dsl/graph_dsl.h"

#include "macro_utils/dt_public_scope.h"
#include "common/ge_inner_error_codes.h"
#include "common/types.h"
#include "common/util.h"
#include "init/gelib.h"
#include "graph/passes/graph_builder_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/manager/graph_var_manager.h"

#include "graph/node.h"
#include "graph/preprocess/hccl_offline_option_builder.h"
#include "ge/ge_api.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
namespace ge {
namespace {
const std::string kNumaConfig2 = R"({
  "cluster":[
    {
      "cluster_nodes" : [
        {
          "node_id" : 0,
          "node_type" : "ATLAS800",
          "ipaddr" : "127.0.0.1",
          "port" : 2509,
          "is_local" : true,
          "item_list" : [
            {
              "item_id" : 0,
              "device_id" : 0
            },
            {
              "item_id" : 1,
              "device_id" : 1
            },
            {
              "item_id" : 2,
              "device_id" : 2
            }
          ]
        },
        {
          "node_id" : 1,
          "node_type" : "ATLAS800",
          "ipaddr" : "127.0.0.2",
          "port" : 2509,
          "is_local" : false,
          "item_list" : [
            {
              "item_id" : 0,
              "device_id" : 0
            },
            {
              "item_id" : 1,
              "device_id" : 1
            }
          ]
        }
      ]
    }
  ],
  "item_def":[
    {
      "item_type":"Ascend910"
    }
  ],
  "node_def":[
    {
      "item": [
        {
          "item_id": "[0]",
          "item_type": "Ascend910"
        }
      ]
    }
  ]
})";

const std::string kNumaConfig1 = R"({
  "cluster":[
    {
      "cluster_nodes" : [
        {
          "node_id" : 0,
          "node_type" : "ATLAS800",
          "ipaddr" : "127.0.0.1",
          "port" : 2509,
          "is_local" : true,
          "item_list" : [
            {
              "item_id" : 0,
              "device_id" : 0
            }
          ]
        }
      ]
    }
  ],
  "item_def":[
    {
      "item_type":"ITEM_TYPE",
      "device_list":[
        {
          "device_id":0
        },
        {
          "device_id":1
        }
      ]
    }
  ]
})";

const std::string kNumaConfig2Invalid = R"({
  "cluster":[
    {
      "cluster_nodes" : [
        {
          "node_id" : 0,
          "node_type" : "ATLAS800",
          "ipaddr" : "127.0.0.1",
          "port" : 2509,
          "is_local" : true,
          "item_list" : [
            {
              "item_id" : 0,
              "device_id" : 0
            },
            {
              "item_id" : 1,
              "device_id" : 1
            },
            {
              "item_id" : 2,
              "device_id" : 2
            }
          ]
        },
        {
          "node_id" : 1,
          "node_type" : "ATLAS800",
          "ipaddr" : "127.0.0.2",
          "port" : 2509,
          "is_local" : false,
          "item_list" : [
            {
              "item_id" : "0"
            },
            {
              "item_id" : "1"
            }
          ]
        }
      ]
    }
  ],
  "item_def":[
    {
      "item_type":"Ascend910"
    }
  ]
})";

const std::string kNumaName1 = "./numa_config_1.json";
const std::string kNumaName2 = "./numa_config_2.json";
}
class UtestHcclOfflineOptionBuilder : public testing::Test {
 protected:
  void SetUp() {
  }

  void TearDown() {
    HcclOfflineOptionBuilder::Instance().Finalize();
  }

  static void SetUpTestCase() {
    std::ofstream json_file_2(kNumaName1.c_str());
    json_file_2 << kNumaConfig2;
    json_file_2.close();
    std::ofstream json_file_1(kNumaName2.c_str());
    json_file_1 << kNumaConfig1;
    json_file_1.close();
  }

  static void TearDownTestSuite() {
    // remove(kNumaName1.c_str());
    // remove(kNumaName2.c_str());
  }
};

TEST_F(UtestHcclOfflineOptionBuilder, InitializeTest) {
  std::string soc_version;
  const std::string topo_config; 
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, topo_config), SUCCESS);
  soc_version = "Ascend910";
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, topo_config), SUCCESS);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().inited_, false);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().logic_rank_table_.empty(), true);
}

TEST_F(UtestHcclOfflineOptionBuilder, Initialize1980Config) {
  const std::string soc_version = "Ascend910";
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, kNumaName1), SUCCESS);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().inited_, true);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().logic_device_ids_.size(), 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().group_to_rank_ids_.size(), 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().group_to_rank_ids_.front().group_rank_list.size(), 5);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().group_to_rank_ids_.front().group_name, "hccl_world_group");
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().device_ids_.size(), 5);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.size(), 2);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).node_id, 0);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).logic_rank_id_to_device_id.size(), 3);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(1).node_id, 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(1).logic_rank_id_to_device_id.size(), 2);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().inited_, true);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, kNumaName1), SUCCESS);
}

TEST_F(UtestHcclOfflineOptionBuilder, InitializeHelperConfig) {
  const std::string soc_version = "Ascend310P3";
  auto options_backup = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> options_map = options_backup;
  options_map.emplace(DISTRIBUTED_CLUSTER_BUILD, "1");
  GetThreadLocalContext().SetGraphOption(options_map);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, kNumaName2), SUCCESS);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().inited_, true);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().logic_device_ids_.size(), 2);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().group_to_rank_ids_.size(), 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().group_to_rank_ids_.front().group_rank_list.size(), 2);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().group_to_rank_ids_.front().group_name, "hccl_world_group");
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().device_ids_.size(), 2);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.size(), 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).node_id, 0);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).logic_rank_id_to_device_id.size(), 2);
  GetThreadLocalContext().SetGraphOption(options_backup);
}

TEST_F(UtestHcclOfflineOptionBuilder, JsonInvalid) {
  std::ofstream json_file_2(kNumaName1.c_str());
  json_file_2 << kNumaConfig2Invalid;
  const std::string soc_version = "Ascend910";
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, kNumaName1), PARAM_INVALID);
  json_file_2 << kNumaConfig2;
  json_file_2.close();
}

TEST_F(UtestHcclOfflineOptionBuilder, CheckAndUpdateNodeInfos) {
  const std::string soc_version = "Ascend310P3";
  auto options_backup = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> options_map = options_backup;
  options_map.emplace(DISTRIBUTED_CLUSTER_BUILD, "1");
  GetThreadLocalContext().SetGraphOption(options_map);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().Initialize(soc_version, kNumaName2), SUCCESS);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().inited_, true);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.size(), 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).node_id, 0);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).logic_rank_id_to_device_id.size(), 2);
  std::map<std::string, std::vector<uint32_t>> device_id_to_rank_ids;
  device_id_to_rank_ids["a:b:c:d"].emplace_back(0);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().CheckAndUpdateNodeInfos(device_id_to_rank_ids), FAILED);
  device_id_to_rank_ids.clear();
  device_id_to_rank_ids["0:0:0:0"].emplace_back(0);
  device_id_to_rank_ids["0:0:0:1"].emplace_back(1);
  device_id_to_rank_ids["0:0:1:0"].emplace_back(3);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().CheckAndUpdateNodeInfos(device_id_to_rank_ids), SUCCESS);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.size(), 1);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).node_id, 0);
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().node_infos_.node_infos.at(0).logic_rank_id_to_device_id.size(), 3);
  GetThreadLocalContext().SetGraphOption(options_backup);
}

TEST_F(UtestHcclOfflineOptionBuilder, UpdateNumaStrForAutoModeFailed) {
  nlohmann::json json1;
  json1["item"] = {{"item_type", 200}};
  nlohmann::json json2;
  json2["node_def"] = {json1};
  EXPECT_EQ(HcclOfflineOptionBuilder::Instance().UpdateNumaStrForAutoMode(json2), FAILED);
}
}
