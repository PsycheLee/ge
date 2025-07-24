/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "common/helper/offline_model_config_parser.h"
#include "analyzer/analyzer.h"
#include "graph/op_desc.h"
#include "graph/utils/graph_utils.h"
#include "macro_utils/dt_public_unscope.h"

#include <vector>
#include "framework/common/debug/ge_log.h"
#include "graph/operator_factory_impl.h"
#include "framework/common/util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "graph/ge_context.h"
#include "ge/ge_api_types.h"
#include "graph/ge_local_context.h"
namespace ge
{
namespace {
const std::string tp_relation_str = R"({
  "deploy_config" :[
    {
      "submodel_name":"submodel0.onnx",
      "deploy_device_id_list":"0:0:0"
    },
    {
      "submodel_name":"submodel1.onnx",
      "deploy_device_id_list":"0:0:1"
    },
    {
      "submodel_name":"submodel2.onnx",
      "deploy_device_id_list":"0:1:0"
    }
  ],
  "model_name_to_instance_id":[
    {
      "submodel_name":"submodel0.onnx",
      "model_instance_id":0
    },
    {
      "submodel_name":"submodel1.onnx",
      "model_instance_id":1
    },
    {
      "submodel_name":"submodel2.onnx",
      "model_instance_id":2
    }
  ],
  "comm_group":[{
    "group_name":"tp_group_name_0",
    "group_rank_list":"[0,1,2]"
  }],
  "rank_table":[
  {
    "rank_id":0,
    "model_instance_id":0
  },
  {
    "rank_id":1,
    "model_instance_id":1
  },
  {
    "rank_id":2,
    "model_instance_id":2
  }
  ]
}
)";
const std::string tp_relation_err_str = R"({
  "deploy_config" :[
    {
      "submodel_name":"submodel0.onnx",
      "deploy_device_id_list":"0:0:0"
    },
    {
      "submodel_name":"submodel1.onnx",
      "deploy_device_id_list":"0:0:1"
    },
    {
      "submodel_name":"submodel2.onnx",
      "deploy_device_id_list":"0:1:0"
    },
  ]
}
)";
const std::string pp_relation_str = R"({
  "deploy_config" :[
    {
      "submodel_name":"submodel0.onnx",
      "deploy_device_id_list":"0:0:0"
    },
    {
      "submodel_name":"submodel1.onnx",
      "deploy_device_id_list":"0:0:1"
    },
    {
      "submodel_name":"submodel2.onnx",
      "deploy_device_id_list":"0:1:0"
    }
  ],
  "model_name_to_instance_id":[
    {
      "submodel_name":"submodel0.onnx",
      "model_instance_id":0
    },
    {
      "submodel_name":"submodel1.onnx",
      "model_instance_id":1
    },
    {
      "submodel_name":"submodel2.onnx",
      "model_instance_id":2
    }
  ],
  "model_relation":[
    {
      "edge_type":"flow",
      "edge_src":"-1:1",
      "edge_dst":"0:0",
      "attrs":{
        "depth":"3"
      }
    },
    {
     "edge_type":"flow",
     "edge_src":"-1:2",
     "edge_dst":"0:1",
     "attrs":{}
    },
    {
      "edge_type":"flow",
      "edge_src":"-1:0",
      "edge_dst":"1:0",
      "attrs":{}
     },
     {
      "edge_type":"flow",
      "edge_src":"0:0",
      "edge_dst":"1:1",
      "attrs":{}
     },
     {
      "edge_type":"flow",
      "edge_src":"0:1",
      "edge_dst":"2:0",
      "attrs":{}
     },
     {
      "edge_type":"flow",
      "edge_src":"0:2",
      "edge_dst":"2:1",
      "attrs":{}
     },
     {
      "edge_type":"flow",
      "edge_src":"1:0",
      "edge_dst":"-1:0",
      "attrs":{}
     },
     {
      "edge_type":"flow",
      "edge_src":"2:0",
      "edge_dst":"-1:1",
      "attrs":{}
     },
     {
      "edge_type":"flow",
      "edge_src":"2:1",
      "edge_dst":"-1:2",
      "attrs":{}
     }
  ]
}
)";
const std::string kTpRelation="./tp_relation.json";
const std::string kTpRelationErr="./tp_relation_err.json";
const std::string kPpRelation="./pp_relation.json";
}
class UtestOfflineModelConfigParser : public testing::Test {
protected:
  void SetUp() {
  }
  void TearDown() {
    OfflineModelConfigParser::Instance().Reset();
  }
  static void SetUpTestCase() {
    std::ofstream tp_json(kTpRelation.c_str());
    tp_json << tp_relation_str;
    tp_json.close();
    std::ofstream tp_json_err(kTpRelationErr.c_str());
    tp_json_err << tp_relation_err_str;
    tp_json_err.close();
    std::ofstream pp_json(kPpRelation.c_str());
    pp_json << pp_relation_str;
    pp_json.close();
  }

  static void TearDownTestSuite() {
    remove(kTpRelation.c_str());
    remove(kTpRelationErr.c_str());
    remove(kPpRelation.c_str());
  }
};

TEST_F(UtestOfflineModelConfigParser, ParserModelWithoutRelationSucc) {
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });

  const string kResourceModelFilePath = "./Models";
  const std::vector<std::string> submodel_names = {"submodel0", "submodel1", "submodel2"};
  system(("mkdir -p " + kResourceModelFilePath).c_str());
  for (auto name : submodel_names) {
    system(("touch " + kResourceModelFilePath + "/" + name + ".onnx").c_str());
  }
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
     kTpRelation, kResourceModelFilePath), SUCCESS);
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
     kTpRelation, kResourceModelFilePath), SUCCESS);
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsActive(), true);
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsTensorParallel(), true);

  std::map<std::string, std::string> error_options;
  error_options[ge::MODEL_RELATION_CONFIG] = "./error";
  GetThreadLocalContext().SetGraphOption(error_options);
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsActive(), false);
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsTensorParallel(), false);
  system(("rm -rf " + kResourceModelFilePath).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserModelByNameWithoutRelationSucc) {
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  const std::vector<std::string> submodel_names = {"submodel0.onnx", "submodel1.onnx", "submodel2.onnx"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
      kTpRelation, submodel_names), SUCCESS);
  // 解析过一次后不会重复解析
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
      kTpRelation, submodel_names), SUCCESS);
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsActive(), true);
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsTensorParallel(), true);
  uint32_t rank_id = 0xFF;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetRankIdBySubmodelName("Wrong", rank_id), FAILED);
  std::map<std::string, std::vector<uint32_t>> device_ids_to_rank_ids;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetLogicDeviceIdToRankIds(device_ids_to_rank_ids), SUCCESS);
  std::map<std::string, std::vector<uint32_t>> group_name_to_rank_ids;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetGroupNameToRankIds(group_name_to_rank_ids), SUCCESS);
  std::string hcom_info;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetCfgGroupNameTable(hcom_info), SUCCESS);
}

TEST_F(UtestOfflineModelConfigParser, ParserModelByNameWithoutFailed) {
  // both file and name are empty
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelation, ""), PARAM_INVALID);
  // multiple names without relation
  const std::vector<std::string> submodel_names = {"submodel0.onnx", "submodel1.onnx", "submodel2.onnx"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig("", submodel_names), FAILED);
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr, submodel_names), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, ParserSubmodelDeployConfig) {
  DeployConfig deploy_config0 = {.submodel_name = "model1", .deploy_device = "0:0:0"};
  DeployConfig deploy_config1 = {.submodel_name = "model2", .deploy_device = ""};
  std::map<std::string, std::string> name_to_logic_dev;
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelDeployConfig({deploy_config0, deploy_config1},
                                                                            name_to_logic_dev), FAILED);
  deploy_config1.deploy_device = "0:0:1";
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelDeployConfig({deploy_config0, deploy_config1},
                                                                            name_to_logic_dev), SUCCESS);
  EXPECT_EQ(name_to_logic_dev.size(), 2);
}

TEST_F(UtestOfflineModelConfigParser, ParserSubmodelInstanceId) {
  SubModelNameId name_to_id = {.submodel_name = "model1", .submode_id = 0};
  std::map<std::string, uint32_t> name_to_instance_id;
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelInstanceId({name_to_id}, name_to_instance_id), SUCCESS);
  SubModelNameId name_to_id1 = {.submodel_name = "", .submode_id = 1};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelInstanceId({name_to_id, name_to_id1},
                                                                          name_to_instance_id), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, ParserSubmodelRelation) {
  // error edge value
  OfflineModelRelation offline_model_relation;
  ConfigModelRelation rela_1 = {.edge_type = "flow", .edge_src = "-1:0:1", .edge_dst = "0:0"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelRelation({rela_1}, offline_model_relation), PARAM_INVALID);
  // error edge type
  ConfigModelRelation rela_2 = {.edge_type = "invalid", .edge_src = "-1:0", .edge_dst = "0:0"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelRelation({rela_2}, offline_model_relation), PARAM_INVALID);
  // error edge value
  ConfigModelRelation rela_3 = {.edge_type = "flow", .edge_src = "-1:a", .edge_dst = "0:0"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelRelation({rela_3}, offline_model_relation), FAILED);

  ConfigModelRelation rela_4 = {.edge_type = "flow", .edge_src = "-1:0", .edge_dst = "0:0"};
  ConfigModelRelation rela_5 = {.edge_type = "flow", .edge_src = "0:0", .edge_dst = "-1:0"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelRelation(
      {rela_4, rela_5}, offline_model_relation), FAILED);

  OfflineModelRelation::SubmodelConfigInfo submodel_info = {.submodel_instance_id = 0, .submodel_name = "model1",
                                                            .submodel_path = "",
                                                            .model_type = PNE_ID_CPU, .rank_id = 0,
                                                            .deploy_logic_device_ids = {},
                                                            .flow_input_mapping = {},
                                                            .flow_output_mapping = {}};
  OfflineModelRelation::SubmodelConfigInfo submodel_info1 = {.submodel_instance_id = 1, .submodel_name = "model2",
                                                            .submodel_path = "",
                                                            .model_type = "", .rank_id = 1,
                                                            .deploy_logic_device_ids = {},
                                                            .flow_input_mapping = {},
                                                            .flow_output_mapping = {}};
  offline_model_relation.submodel_name_to_info_[submodel_info.submodel_name] =  submodel_info;
  offline_model_relation.submodel_name_to_info_[submodel_info1.submodel_name] =  submodel_info1;
  ConfigModelRelation rela_6 = {.edge_type = "flow", .edge_src = "-1:0", .edge_dst = "0:0"};
  ConfigModelRelation rela_7 = {.edge_type = "flow", .edge_src = "-1:1", .edge_dst = "1:0"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelRelation(
      {rela_7, rela_6}, offline_model_relation), SUCCESS);
  EXPECT_EQ(offline_model_relation.submodel_name_to_info_["model1"].flow_input_mapping.size(), 1);
  EXPECT_EQ(offline_model_relation.submodel_name_to_info_["model1"].flow_output_mapping.size(), 0);
  EXPECT_EQ(offline_model_relation.submodel_name_to_info_["model2"].flow_input_mapping.size(), 1);
  EXPECT_EQ(offline_model_relation.submodel_name_to_info_["model2"].flow_output_mapping.size(), 0);
  EXPECT_EQ(offline_model_relation.IsCpuModel("model1"), true);
  EXPECT_EQ(offline_model_relation.IsCpuModel("model2"), false);

  ConfigModelRelation rela_8 = {.edge_type = "flow", .edge_src = "2:0", .edge_dst = "-1:0"};
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserSubmodelRelation(
    {rela_4, rela_5, rela_8}, offline_model_relation), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, InitSubmodelInfos) {
  std::map<std::string, std::string> name_to_logic_dev_list = {{"model1", "0:0:0"}};
  std::map<std::string, uint32_t> name_to_instance_ids = {{"model1", 0U}};
  OfflineModelRelation offline_model_relation;
  EXPECT_EQ(offline_model_relation.InitSubmodelInfos(name_to_logic_dev_list, name_to_instance_ids), FAILED);
  OfflineModelRelation::SubmodelConfigInfo submodel_info = {.submodel_instance_id = 0, .submodel_name = "model1",
                                                            .submodel_path = "",
                                                            .model_type = PNE_ID_CPU, .rank_id = 0,
                                                            .deploy_logic_device_ids = {},
                                                            .flow_input_mapping = {},
                                                            .flow_output_mapping = {}};
  OfflineModelRelation::SubmodelConfigInfo submodel_info1 = {.submodel_instance_id = 1, .submodel_name = "model2",
                                                            .submodel_path = "",
                                                            .model_type = "",  .rank_id = 1,
                                                            .deploy_logic_device_ids = {},
                                                            .flow_input_mapping = {},
                                                            .flow_output_mapping = {}};
  offline_model_relation.submodel_name_to_info_[submodel_info.submodel_name] =  submodel_info;
  auto &name_to_file = offline_model_relation.submodel_name_to_file_list_;
  name_to_file["model1"] = "./file";
  name_to_logic_dev_list["model1"] = "0:0:0:0:0";
  EXPECT_EQ(offline_model_relation.InitSubmodelInfos(name_to_logic_dev_list, name_to_instance_ids), PARAM_INVALID);
  name_to_logic_dev_list["model1"] = "0:0:a";
  EXPECT_EQ(offline_model_relation.InitSubmodelInfos(name_to_logic_dev_list, name_to_instance_ids), FAILED);
  name_to_logic_dev_list["model1"] = "0:0:0";
  EXPECT_EQ(offline_model_relation.InitSubmodelInfos(name_to_logic_dev_list, {}), SUCCESS);
  // model2 do not have instance id
  offline_model_relation.submodel_name_to_info_[submodel_info1.submodel_name] =  submodel_info1;
  EXPECT_EQ(offline_model_relation.InitSubmodelInfos(name_to_logic_dev_list, name_to_instance_ids), FAILED);
  // model3 don not existed in submodel info
  name_to_instance_ids["model3"] = 1;
  EXPECT_EQ(offline_model_relation.InitSubmodelInfos(name_to_logic_dev_list, name_to_instance_ids), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, ResolveSubmodelPathFailed) {
  const string kResourceModelFilePath = "./Models";
  std::map<std::string, std::string> name_to_file;
  EXPECT_EQ(OfflineModelConfigParser::Instance().ResolveSubmodelPath(kResourceModelFilePath, name_to_file), FAILED);

  const std::vector<std::string> submodel_names = {"submodel0", "submodel1", "submodel2"};
  system(("mkdir -p " + kResourceModelFilePath).c_str());

  const std::string file_name = kResourceModelFilePath + "/" + "submodel0" + ".onnx";
  EXPECT_EQ(OfflineModelConfigParser::Instance().ResolveSubmodelPath(file_name, name_to_file), FAILED);
  system(("touch " + kResourceModelFilePath + "/" + ".onnx").c_str());
  EXPECT_EQ(OfflineModelConfigParser::Instance().ResolveSubmodelPath(kResourceModelFilePath, name_to_file), SUCCESS);
  system(("rm -rf " + kResourceModelFilePath).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserModelWithRelationFailed) {
  OfflineModelRelation model_relation;
  auto &model_info = model_relation.submodel_name_to_info_["model1"];
  auto &output_info = model_info.flow_output_mapping;
  OfflineModelRelation::EdgeInfo edge = {.related_model_instance_id = 1, .related_indices = 1};
  output_info[1] = {edge};
  std::map<std::string, std::map<uint32_t, uint32_t>> input_name_to_indices;
  std::map<std::string, std::map<uint32_t, uint32_t>> output_name_to_indices;
  auto ret = model_relation.GetRelatedSubmodelnameAndIndices("model1", input_name_to_indices, output_name_to_indices);
  EXPECT_EQ(ret, FAILED);
  model_relation.submode_id_to_name_[1] = "model2";
  auto &input = model_info.flow_input_mapping;
  OfflineModelRelation::EdgeInfo edge2 = {.related_model_instance_id = 2, .related_indices = 1};
  input[1] = {edge2};
  ret = model_relation.GetRelatedSubmodelnameAndIndices("model1", input_name_to_indices, output_name_to_indices);
  EXPECT_EQ(ret, FAILED);
}

TEST_F(UtestOfflineModelConfigParser, GetInfoFailedResultOfNotParser) {
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsCpuModel("model"), false);
  std::string dev_id;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetLogicDeviceId("model", dev_id), FAILED);
  std::vector<std::string> model_files;
  OfflineModelConfigParser::Instance().GetAllModelFiles(model_files);
  EXPECT_EQ(model_files.size(), 0);
  std::map<uint32_t, uint32_t> related_indices;
  OfflineModelConfigParser::Instance().GetModelInputIndices("model", related_indices);
  EXPECT_EQ(related_indices.size(), 0);
  std::string model_name;
  OfflineModelConfigParser::Instance().GetModelNameByFileName("modelfile", model_name);
  EXPECT_EQ(related_indices.size(), 0);
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailed) {
  // Invalid offline model path
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
     kTpRelation, "FakePath"), FAILED);
  const string kResourceModelFilePath = "./Models";
  const std::vector<std::string> submodel_names = {"submodel0", "submodel1", "submodel2"};
  system(("mkdir -p " + kResourceModelFilePath).c_str());
  for (auto name : submodel_names) {
    system(("touch " + kResourceModelFilePath + "/" + name + ".onnx").c_str());
  }
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
     "", kResourceModelFilePath), FAILED);
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(
     kTpRelationErr, kResourceModelFilePath), FAILED);
  system(("rm -rf " + kResourceModelFilePath).c_str());
}

TEST_F(UtestOfflineModelConfigParser, SetGroupNameToRankIdsFailed) {
  // RANK LIST without []
  CfgCommGroup comm_group = {.group_name = "tp_name", .rank_list = "aaaa"};
  OfflineModelRelation model_relation;
  EXPECT_EQ(model_relation.SetGroupNameToRankIds({comm_group}), FAILED);
  // RANK LIST is not a number
  comm_group.rank_list = "[0, 99999999999999999999999999999999999999999999999999999999999999999999999999999999]";
  EXPECT_EQ(model_relation.SetGroupNameToRankIds({comm_group}), FAILED);
  comm_group.rank_list = "[0,10,]";
  EXPECT_EQ(model_relation.SetGroupNameToRankIds({comm_group}), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, SetRankIdToModelIdsFailed) {
  CfgRankTable rank_table1 = {.rank_id = 0, .submodel_instance_id = 1};
  CfgRankTable rank_table2 = {.rank_id = 2, .submodel_instance_id = 1};
  OfflineModelRelation model_relation;
  EXPECT_EQ(model_relation.SetRankIdToModelIds({rank_table1, rank_table2}), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, GetHcomInfoFailedNotParser) {
  EXPECT_EQ(OfflineModelConfigParser::Instance().IsWithHcomInfo(), false);
  uint32_t rank_id;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetRankIdBySubmodelName("STUB", rank_id), FAILED);
  std::map<std::string, std::vector<uint32_t>> device_ids_to_rank_ids;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetLogicDeviceIdToRankIds(device_ids_to_rank_ids), FAILED);
  std::map<std::string, std::vector<uint32_t>> group_name_to_rank_ids;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetGroupNameToRankIds(group_name_to_rank_ids), FAILED);
  std::string hcom_info;
  EXPECT_EQ(OfflineModelConfigParser::Instance().GetCfgGroupNameTable(hcom_info), FAILED);
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedWithEmpty) {
  const string kResourceModelFilePath = "./Models";
  const std::vector<std::string> submodel_names = {"submodel0", "submodel1", "submodel2"};
  system(("mkdir -p " + kResourceModelFilePath).c_str());
  OfflineModelRelation model_relation;
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelation, kResourceModelFilePath),
            PARAM_INVALID);
  std::vector<std::string> src_graph_names;
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelation, src_graph_names),
            PARAM_INVALID);
  system(("rm -rf " + kResourceModelFilePath).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedEmptyName) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";

  const std::string tp_relation_err_str0 = R"({
    "deploy_config" :[
      {
        "submodel_name":"",
        "deploy_device_id_list":""
      }
    ]
  }
  )";
  std::ofstream tp_json_err(kTpRelationErr0.c_str());
  tp_json_err << tp_relation_err_str0;
  tp_json_err.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            FAILED);
  system(("rm -rf " + kTpRelationErr0).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedEmptyNameRelatedId) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";
  const std::string tp_relation_err_str1 = R"({
    "deploy_config" :[
      {
        "submodel_name":"submodel0",
        "deploy_device_id_list":"0:0:0"
      }
    ],
    "model_name_to_instance_id":[
      {
        "submodel_name":"",
        "model_instance_id":0
      }
    ]
  }
  )";
  std::ofstream tp_json_err1(kTpRelationErr0.c_str());
  tp_json_err1 << tp_relation_err_str1;
  tp_json_err1.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            FAILED);
  system(("rm -rf " + kTpRelationErr0).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedLackingName) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";
  const std::string tp_relation_right0 = R"({
    "deploy_config" :[
      {
        "submodel_name":"submodel0",
        "deploy_device_id_list":"0:0:0"
      }
    ],
    "model_name_to_instance_id":[
      {
        "submodel_name":"submodel0",
        "model_instance_id":0
      }
    ]
  }
  )";
  std::ofstream tp_json_err2(kTpRelationErr0.c_str());
  tp_json_err2 << tp_relation_right0;
  tp_json_err2.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            FAILED);
  system(("rm -rf " + kTpRelationErr0).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedRankingStrInvalid) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";
  OfflineModelRelation::SubmodelConfigInfo submodel_info;
  model_relation.submodel_name_to_file_list_["submodel0"] = "./Models";
  model_relation.submodel_name_to_info_["submodel0"] = submodel_info;
  const std::string tp_relation_right0 = R"({
    "deploy_config" :[
      {
        "submodel_name":"submodel0",
        "deploy_device_id_list":"0:0:0"
      }
    ],
    "model_name_to_instance_id":[
      {
        "submodel_name":"submodel0",
        "model_instance_id":0
      }
    ],
    "comm_group":[{
    "group_name":"tp_group",
    "group_rank_list":""
    }]
  }
  )";
  std::ofstream tp_json_err2(kTpRelationErr0.c_str());
  tp_json_err2 << tp_relation_right0;
  tp_json_err2.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            PARAM_INVALID);
  system(("rm -rf " + kTpRelationErr0).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedConfictRankid) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";
  OfflineModelRelation::SubmodelConfigInfo submodel_info;
  model_relation.submodel_name_to_file_list_["submodel0"] = "./Models";
  model_relation.submodel_name_to_info_["submodel0"] = submodel_info;
  const std::string tp_relation_right0 = R"({
    "deploy_config" :[
      {
        "submodel_name":"submodel0",
        "deploy_device_id_list":"0:0:0"
      }
    ],
    "model_name_to_instance_id":[
      {
        "submodel_name":"submodel0",
        "model_instance_id":0
      }
    ],
    "comm_group":[{
    "group_name":"tp_group",
    "group_rank_list":"[0,1]"
    }],
    "rank_table":[
    {
      "rank_id":0,
      "model_instance_id":0
    },
    {
      "rank_id":0,
      "model_instance_id":1
    },
    {
      "rank_id":2,
      "model_instance_id":1
    }
    ]
  }
  )";
  std::ofstream tp_json_err2(kTpRelationErr0.c_str());
  tp_json_err2 << tp_relation_right0;
  tp_json_err2.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            FAILED);
  system(("rm -rf " + kTpRelationErr0).c_str());
}

TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedCheckHcomInvalid) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";
  OfflineModelRelation::SubmodelConfigInfo submodel_info;
  model_relation.submodel_name_to_file_list_["submodel0"] = "./Models";
  model_relation.submodel_name_to_info_["submodel0"] = submodel_info;
  const std::string tp_relation_right0 = R"({
    "deploy_config" :[
      {
        "submodel_name":"submodel0",
        "deploy_device_id_list":"0:0:0"
      }
    ],
    "model_name_to_instance_id":[
      {
        "submodel_name":"submodel0",
        "model_instance_id":0
      }
    ],
    "comm_group":[{
    "group_name":"tp_group",
    "group_rank_list":"[0,1]"
    }]
  }
  )";
  std::ofstream tp_json_err2(kTpRelationErr0.c_str());
  tp_json_err2 << tp_relation_right0;
  tp_json_err2.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            FAILED);
  system(("rm -rf " + kTpRelationErr0).c_str());
}


TEST_F(UtestOfflineModelConfigParser, ParserOfflineModelConfigFailedPPInvalidRelationType) {
  OfflineModelRelation model_relation;
  const std::string kTpRelationErr0="./tp_relation_err.json";
  OfflineModelRelation::SubmodelConfigInfo submodel_info;
  model_relation.submodel_name_to_file_list_["submodel0"] = "./Models";
  model_relation.submodel_name_to_info_["submodel0"] = submodel_info;
  const std::string tp_relation_right0 =  R"({
  "deploy_config" :[
    {
      "submodel_name":"submodel0",
      "deploy_device_id_list":"0:0:0"
    }
  ],
  "model_name_to_instance_id":[
    {
      "submodel_name":"submodel0",
      "model_instance_id":0
    }
  ],
  "model_relation":[
    {
      "edge_type":"unknwon",
      "edge_src":"-1:1",
      "edge_dst":"0:0",
      "attrs":{
        "depth":"3"
      }
    }
  ]
}
)";
  std::ofstream tp_json_err2(kTpRelationErr0.c_str());
  tp_json_err2 << tp_relation_right0;
  tp_json_err2.close();
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, model_relation),
            PARAM_INVALID);
  system(("rm -rf " + kTpRelationErr0).c_str());
}
}
