/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "compiler/offline/main_impl.h"
#include "ge_running_env/path_utils.h"
#include "ge_running_env/atc_utils.h"
#include "ge_running_env/op_reg.h"
#include "graph/ge_local_context.h"
#include "graph/ge_global_options.h"

#include "utils/model_factory.h"
#include "parser/common/op_registration_tbe.h"
#include "ge_graph_dsl/assert/graph_assert.h"
#include "framework/omg/parser/parser_inner_ctx.h"
#include "utils/graph_utils.h"
#include "types.h"
#include "init_ge.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "graph/preprocess/hccl_offline_option_builder.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "common/helper/offline_model_config_parser.h"
DECLARE_bool(help);
DECLARE_int32(virtual_type);
DECLARE_string(model);

namespace ge {
class AtcCommonSTest : public AtcTest {
  void SetUp() {
    GeRunningEnvFaker::SetEnvForOfflineSoPack();
  }
};

TEST_F(AtcCommonSTest, pb_model_common_1) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  //"--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_status_check_error) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  //"--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--status_check=3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_set_out_tensor_names) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }

  GetParserContext().out_tensor_names.push_back("out_tensor");

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  //"--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_common_2) {
  unsetenv("ASCEND_OPP_PATH");
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_2");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string keep_dtype = "--keep_dtype=st_run_data/config/keep_dtype.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=add_test_1:0:FP16",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--display_model_info=1",
                  "--precision_mode=force_fp16",
                  "--input_fp16_nodes=Placeholder_1",
                  "--save_original_model=true",
                  const_cast<char *>(keep_dtype.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

void MainImplSetUp() {
  std::string opp_path = "./opp/";
  system(("mkdir -p " + opp_path).c_str());
  setenv("ASCEND_OPP_PATH", opp_path.c_str(), 1);

  std::string scene_path = opp_path + "scene.info";
  system(("touch " + scene_path).c_str());
  system(("echo 'os=linux' > " + scene_path).c_str());
  system(("echo 'arch=x86_64' >> " + scene_path).c_str());

  system("pwd");

  std::string path_vendors = opp_path + "vendors";
  std::string path_config = path_vendors + "/config.ini";
  system(("mkdir -p " + path_vendors).c_str());
  system(("echo 'load_priority=customize' > " + path_config).c_str());

  std::string inner_x86_proto_path = opp_path + "built-in" + "/op_proto/lib/linux/x86_64/";
  system(("mkdir -p " + inner_x86_proto_path).c_str());
  inner_x86_proto_path += "libopsproto_rt2.0.so";
  system(("touch " + inner_x86_proto_path).c_str());
  system(("echo 'ops proto x86 ' > " + inner_x86_proto_path).c_str());

  std::string inner_x86_tiling_path = opp_path + "built-in" + "/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/";
  system(("mkdir -p " + inner_x86_tiling_path).c_str());
  inner_x86_tiling_path += "libopmaster_rt2.0.so";
  system(("touch " + inner_x86_tiling_path).c_str());
  system(("echo 'op tiling_x86 ' > " + inner_x86_tiling_path).c_str());
}

void MainImplTearDown() {
  std::string opp_path = "./opp/";
  system(("rm -r " + opp_path).c_str());
}
void CheckPrecisionModeParamValid_Failed_WhenValueInvalid(const std::string &om_arg,
                                                          const std::string &output_arg) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=3",
                  const_cast<char *>(om_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=\"Ascend310\"",
                  "--deterministic=1",
                  "--input_format=NCHW",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--precision_mode=invalid"};
  (void) main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  std::string ge_option;
  EXPECT_NE(ge::GetThreadLocalContext().GetOption(ge::PRECISION_MODE, ge_option), ge::GRAPH_SUCCESS);
}

void CheckPrecisionModeV2ParamValid_Failed_WhenValueInvalid(const std::string &om_arg,
                                                            const std::string &output_arg) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=3",
                  const_cast<char *>(om_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=\"Ascend310\"",
                  "--deterministic=1",
                  "--input_format=NCHW",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--precision_mode_v2=invalid"};
  (void) main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  std::string ge_option;
  EXPECT_NE(ge::GetThreadLocalContext().GetOption(ge::PRECISION_MODE_V2, ge_option), ge::GRAPH_SUCCESS);
}

void CheckPrecisionModev2ParamValid_Failed_WhenConfigBoth(const std::string &om_arg,
                                                          const std::string &output_arg) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=3",
                  const_cast<char *>(om_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=\"Ascend310\"",
                  "--deterministic=1",
                  "--input_format=NCHW",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--precision_mode_v2=fp16",
                  "--precision_mode=force_fp16"};
  (void) main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  std::string ge_option;
  EXPECT_NE(ge::GetThreadLocalContext().GetOption(ge::PRECISION_MODE_V2, ge_option), ge::GRAPH_SUCCESS);
  EXPECT_NE(ge::GetThreadLocalContext().GetOption(ge::PRECISION_MODE, ge_option), ge::GRAPH_SUCCESS);
  FLAGS_precision_mode = "";
  FLAGS_precision_mode_v2 = "";
}

void CheckPrecisionModeParamValid_Success(const std::string &om_arg,
                                          const std::string &output_arg) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=3",
                  const_cast<char *>(om_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=\"Ascend310\"",
                  "--deterministic=1",
                  "--input_format=NCHW",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--precision_mode=force_fp16"};
  ge::GEFinalize();
  (void) main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  std::string ge_option;
  EXPECT_EQ(ge::GetThreadLocalContext().GetOption(ge::PRECISION_MODE, ge_option), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(ge_option.c_str(), "force_fp16");
  FLAGS_precision_mode = "";
  FLAGS_precision_mode_v2 = "";
}

void CheckPrecisionModeV2ParamValid_Success(const std::string &om_arg,
                                            const std::string &output_arg) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=3",
                  const_cast<char *>(om_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=\"Ascend310\"",
                  "--deterministic=1",
                  "--input_format=NCHW",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--precision_mode_v2=fp16"};
  (void) main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  std::string ge_option;
  EXPECT_EQ(ge::GetThreadLocalContext().GetOption(ge::PRECISION_MODE_V2, ge_option), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(ge_option.c_str(), "fp16");
}
std::string Generatefile(const std::string &file_type, const std::string &file_name) {
  std::string pwd = __FILE__;
  std::size_t idx = pwd.find_last_of("/");
  pwd = pwd.substr(0, idx);
  std::string om_file = pwd + "/" + file_name;
  return file_type + om_file;
}
// 这些用例需要操作文件，性能较差，为了提升性能，将用例合并。
TEST_F(AtcCommonSTest, CheckPrecisionModeAndPrecisionModeV2) {
  MainImplSetUp();
  std::string om_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = Generatefile("--output=", "tmp");
  ge::GetThreadLocalContext().SetGlobalOption({});
  ge::GetThreadLocalContext().SetSessionOption({});
  ge::GetThreadLocalContext().SetGraphOption({});
  CheckPrecisionModeParamValid_Failed_WhenValueInvalid(om_arg, output_arg);
  CheckPrecisionModeV2ParamValid_Failed_WhenValueInvalid(om_arg, output_arg);
  CheckPrecisionModev2ParamValid_Failed_WhenConfigBoth(om_arg, output_arg);
  CheckPrecisionModeParamValid_Success(om_arg, output_arg);
  CheckPrecisionModeV2ParamValid_Success(om_arg, output_arg);
  remove(Generatefile("", "tmp.om").c_str());
  MainImplTearDown();
}
TEST_F(AtcCommonSTest, pb_keep_dtype_invalid) {
  unsetenv("ASCEND_OPP_PATH");
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_2");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string keep_dtype = "--keep_dtype=invalid";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--display_model_info=1",
                  "--precision_mode=force_fp16",
                  "--input_fp16_nodes=Placeholder_1",
                  "--save_original_model=true",
                  const_cast<char *>(keep_dtype.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_fp16_and_NCIHWC0) {
  ge::char_t current_path[MMPA_MAX_PATH] = {'\0'};
  getcwd(current_path, MMPA_MAX_PATH);
  mmSetEnv("ASCEND_WORK_PATH", current_path, 1);
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_2");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=Placeholder_1",
                  "--is_input_adjust_hw_layout=true",
                  "--is_output_adjust_hw_layout=true",
                  "--status_check=0"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  std::string check_report_path = current_path;
  check_report_path += "/check_result.json";
  EXPECT_EQ(mmAccess(check_report_path.c_str()), EN_OK);
  unsetenv("ASCEND_WORK_PATH");
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
  CHECK_GRAPH(PreRunBegin) {
    EXPECT_EQ(graph->GetDirectNodesSize(), 3);
  };
}

TEST_F(AtcCommonSTest, pb_model_auto_tune_mode) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--auto_tune_mode=RL,GA",
                  "--status_check=0"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_exeom_for_nano_mode) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_exeom_for_nano");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output=" + om_path;
  char *argv[] = {"atc",
                  "--mode=30",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--out_nodes=add_test_1:0",
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend035",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=Placeholder_1",
                  "--is_input_adjust_hw_layout=true",
                  "--is_output_adjust_hw_layout=true",
                  "--status_check=0"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(IsFile((om_path + ".dbg").c_str()), true);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_exeom_for_nano_mode_fail01) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_exeom_for_nano");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output=" + om_path;
  char *argv[] = {"atc",
                  "--mode=30",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--out_nodes=add_test_1:0",
                  "--framework=3", // FrameworkType
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=Placeholder_1",
                  "--is_input_adjust_hw_layout=true",
                  "--is_output_adjust_hw_layout=true",
                  "--status_check=0"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_exeom_for_nano_mode_fail02) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_exeom_for_nano");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output=" + om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--out_nodes=add_test_1:0",
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend035",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=Placeholder_1",
                  "--is_input_adjust_hw_layout=true",
                  "--is_output_adjust_hw_layout=true",
                  "--status_check=0"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_exeom_for_nano_mode_fail03) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  "--mode=30",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=0", // FrameworkType
                  "--soc_version=Ascend035",
                  "--weight=",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_only_precheck) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--mode=3", // FrameworkType
                  "--framework=3", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}
TEST_F(AtcCommonSTest, pb_model_precheck_fail) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  "--model=3",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--status_check=0",
                  "--compression_optimize_conf=./"};
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_with_weight_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_sparse_weight) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend910B2",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--sparsity=1",
                  "--allow_hf32=true",
                  "--status_check=0"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_weight_compress_both_exist) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string compress_weight_conf = "--compress_weight_conf=st_run_data/config/compress_weight_nodes.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--enable_compress_weight=true",
                  const_cast<char *>(compress_weight_conf.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_weight_compress_conf_invalid) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string compress_weight_conf = "--compress_weight_conf=st_run_data/invalid";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--enable_compress_weight=true",
                  const_cast<char *>(compress_weight_conf.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_weight_compress_enable_invalid) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--enable_compress_weight=invalid",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_out_node_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=invalid:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_out_node_leak_port) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_out_node_port_not_digit) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  std::string op_name_map = "--op_name_map=st_run_data/config/opname_map.cfg";
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:a",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(op_name_map.c_str()),
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, onnx_model_common) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "onnx_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/test.onnx";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=5", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--out_nodes=Conv_0:0;Add_0:0",
                  "--soc_version=Ascend310",
                  "--output_type=Conv_0:0:FP32;Add_0:0:FP16",
                  "--input_shape=x:1,3,640,640",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, onnx_model_common_2) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "onnx_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/test.onnx";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=5", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--out_nodes=Conv_0:0;Add_0:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=Conv_0:0:FP32;Add_0:0:FP16",
                  "--input_shape=x:1,3,640,640",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, onnx_model_input_format_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "onnx_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/test.onnx";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=5", // FrameworkType
                  "--weight=st_run_data/not_exist",
                  "--out_nodes=Conv_0:0;Add_0:0",
                  "--soc_version=Ascend310",
                  "--input_format=NC1HWC0",
                  "--output_type=Conv_0:0:FP32;Add_0:0:FP16",
                  "--input_shape=x:1,3,640,640",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, mindspore_model_common) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "ms_1");
  auto path = ModelFactory::GenerateModel_1(true, true);
  std::string model_arg = "--model="+path;
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--status_check=0",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);

  char *argv_invalid_name[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--status_check=0",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--input_shape=data_invalid:1,1",
  };
  ret = main_impl(sizeof(argv_invalid_name)/sizeof(argv_invalid_name[0]), argv_invalid_name);
  EXPECT_NE(ret, 0);

  char *argv_invalid_type[] = {"atc",
                               const_cast<char *>(model_arg.c_str()),
                               const_cast<char *>(output_arg.c_str()),
                               "--framework=1", // FrameworkType
                               "--out_nodes=relu:0",
                               "--soc_version=Ascend310",
                               "--input_format=NCHW",
                               "--output_type=FP32",
                               "--status_check=0",
                               "--host_env_os=linux",
                               "--host_env_cpu=x86_64",
                               "--input_shape=relu1:1,1",
  };
  ret = main_impl(sizeof(argv_invalid_type)/sizeof(argv_invalid_type[0]), argv_invalid_type);
  EXPECT_NE(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it

  CHECK_GRAPH(PreRunBegin) {
    EXPECT_EQ(graph->GetDirectNodesSize(), 5);
  };
}

/*
 * -------------------------------------------------
 *             data
 *              |
 *            netouput
 * -------------------------------------------------
 * 测试步骤
 * 1.构造单个计算图1，data和netputput直连
 * 2.调用atc接口生成om
 * 预期结果
 * 1.图1·编译成功，PreRunAfterOptimize2后图内有三个节点（data/memcpy/netoutput）
 */
TEST_F(AtcCommonSTest, mindspore_model_data_to_netoutput) {
  // 设置环境变量
  const char_t * const kEnvValue = "SET_CAPA_VALUE";
  char_t npu_collect_path[MMPA_MAX_PATH] = {};
  mmRealPath(".", &npu_collect_path[0U], MMPA_MAX_PATH);
  const std::string fail_collect_path = (std::string(&npu_collect_path[0U]) + "/mock_fail");
  mmSetEnv(kEnvValue, fail_collect_path.c_str(), 1);

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "ms_data_to_netoutput");
  auto path = ModelFactory::GenerateModel_data_to_netoutput(false, false);
  std::string model_arg = "--model="+path;
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--status_check=0",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64",
                  "--log=debug"
                  };

  DUMP_GRAPH_WHEN("PreRunAfterOptimize2")
  ge::GEFinalize();
  GeRunningEnvFaker ge_env;
  ge_env.InstallDefault();
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it

  CHECK_GRAPH(PreRunAfterOptimize2) {
    EXPECT_EQ(graph->GetDirectNodesSize(), 3);
  };
  // 清理环境变量
  mmSetEnv(kEnvValue, "", 1);
}

TEST_F(AtcCommonSTest, mindspore_model_atc_scalar_inputshape) {
  // 设置环境变量
  const char_t * const kEnvValue = "SET_CAPA_VALUE";
  char_t npu_collect_path[MMPA_MAX_PATH] = {};
  mmRealPath(".", &npu_collect_path[0U], MMPA_MAX_PATH);
  const std::string fail_collect_path = (std::string(&npu_collect_path[0U]) + "/mock_fail");
  mmSetEnv(kEnvValue, fail_collect_path.c_str(), 1);

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "ms_data_to_netoutput");
  auto path = ModelFactory::GenerateModel_data_to_netoutput(false, false);
  std::string model_arg = "--model="+path;
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--input_shape=data;data1:-1,3,2",
                  "--status_check=0",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64"
                  };

  DUMP_GRAPH_WHEN("PreRunAfterOptimize2")
  ge::GEFinalize();
  GeRunningEnvFaker ge_env;
  ge_env.InstallDefault();
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  char *argv2[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--input_shape=:;data1:-1,3,2",
                  "--status_check=0",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64"
                  };
  ret = main_impl(sizeof(argv2)/sizeof(argv2[0]), argv2);
  EXPECT_NE(ret, 0);
  char *argv3[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--out_nodes=relu:0",
                  "--soc_version=Ascend310",
                  "--input_format=NCHW",
                  "--output_type=FP32",
                  "--input_shape=data:-1,3,2;data1:",
                  "--status_check=0",
                  "--host_env_os=linux",
                  "--host_env_cpu=x86_64"
                  };
  ret = main_impl(sizeof(argv3)/sizeof(argv3[0]), argv3);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it

  // 清理环境变量
  mmSetEnv(kEnvValue, "", 1);
}

// depends on mindspore success
TEST_F(AtcCommonSTest, om_convert_to_json) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "ms_1_linux_x86_64");

  // test convert to json
  std::string om_arg = "--om=" + om_path + ".om";
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(om_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=1",
                                  "--status_check=0"
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(IsFile((om_path + ".json").c_str()), true);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, om_fusion_convert_to_json) {
  auto om_path = PathJoin(GetRunPath().c_str(), "models");
  om_path = PathJoin(om_path.c_str(), "ms1_1");

  // test convert to json
  std::string om_arg = "--om=" + om_path + ".txt";
  std::string json_arg = "--json=" + om_path + ".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(om_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=5"};
  EXPECT_EQ(main_impl(sizeof(convert_to_json_argv) / sizeof(convert_to_json_argv[0]), convert_to_json_argv), SUCCESS);
  EXPECT_TRUE(IsFile((om_path + ".json").c_str()));
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, om_fusion_convert_to_json_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "models");
  om_path = PathJoin(om_path.c_str(), "ms1_1");

  // test convert to json
  std::string om_arg = "--om=" + om_path + ".prototxt";
  std::string json_arg = "--json=" + om_path + ".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(om_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=5"};
  auto ret = main_impl(sizeof(convert_to_json_argv) / sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, -1); // invalid om
  EXPECT_TRUE(IsFile((om_path + ".json").c_str()));
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, empty_om_fusion_convert_to_json_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "models");
  om_path = PathJoin(om_path.c_str(), "ms1_1");

  std::string json_arg = "--json=" + om_path + ".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=5"};
  auto ret = main_impl(sizeof(convert_to_json_argv) / sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, om_convert_to_json_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "ms_1");

  // test convert to json
  std::string om_arg = "--om=st_run_data/origin_model/not_exist.om";
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(om_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=1",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, om_display_info) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "ms_1_linux_x86_64");

  // test convert to json
  std::string om_arg = "--om=" + om_path + ".om";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(om_arg.c_str()),
                                  "--mode=6",
                                  "--status_check=0"
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, origin_model_convert_to_json_without_dump_mode) {
  ReInitGe();
  std::string model_arg = "--om=st_run_data/origin_model/add.pb";
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "pb_json_1");
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(model_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--framework=3", // FrameworkType
                                  "--mode=1",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(IsFile((om_path + ".json").c_str()), true);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, origin_model_convert_to_json_with_dump_mode) {
  ReInitGe();
  std::string model_arg = "--om=st_run_data/origin_model/add.pb";
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "pb_json_1");
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(model_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--framework=3", // FrameworkType
                                  "--mode=1",
                                  "--dump_mode=1",
                                  "--out_nodes=add_test_1:0",
                                  "--input_shape=Placeholder_1:1,256,256,3",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(IsFile((om_path + ".json").c_str()), true);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, origin_model_convert_to_json_invalid_framework) {
  ReInitGe();
  std::string model_arg = "--om=st_run_data/origin_model/add.pb";
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "pb_json_1");
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(model_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--framework=10", // FrameworkType
                                  "--mode=1",
                                  "--out_nodes=add_test_1:0",
                                  "--input_shape=Placeholder_1:1,256,256,3",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, origin_model_convert_to_json_invalid_dump_mode) {
  ReInitGe();
  std::string model_arg = "--om=st_run_data/origin_model/add.pb";
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "pb_json_1");
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(model_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--framework=10", // FrameworkType
                                  "--mode=1",
                                  "--dump_mode=10",
                                  "--out_nodes=add_test_1:0",
                                  "--input_shape=Placeholder_1:1,256,256,3",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pbtxt_convert_to_json) {
  ReInitGe();
  std::string model_arg = "--om=st_run_data/origin_model/origin.txt";
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "pbtxt_json");
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(model_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=5",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(IsFile((om_path + ".json").c_str()), true);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pbtxt_convert_to_json_file_not_exist) {
  ReInitGe();
  std::string model_arg = "--om=st_run_data/invalid";
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "pbtxt_json");
  std::string json_arg = "--json="+om_path+".json";
  char *convert_to_json_argv[] = {"atc",
                                  const_cast<char *>(model_arg.c_str()),
                                  const_cast<char *>(json_arg.c_str()),
                                  "--mode=5",
                                  };
  auto ret = main_impl(sizeof(convert_to_json_argv)/sizeof(convert_to_json_argv[0]), convert_to_json_argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_shape_dynamic) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=Placeholder_1:[-1]",
                  "--log=debug"
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
  CHECK_GRAPH(PreRunBegin) {
    EXPECT_EQ(graph->GetDirectNodesSize(), 3);
  };
}

TEST_F(AtcCommonSTest, pb_model_input_shape_range) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=Placeholder_1:[-1]",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
  CHECK_GRAPH(PreRunBegin) {
    EXPECT_EQ(graph->GetDirectNodesSize(), 3);
  };
}

TEST_F(AtcCommonSTest, pb_model_input_shape_with_invalid_input_op) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_shape=add_test_1:[-1]",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=add_test_1:[-1]",
  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_shape_range_node_not_exist) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=invalid:[1~8,256,256,-1]",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_shape_range_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=add_test_1:[1~-1,256,256,-1]",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_shape_range_lead_brace) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=add_test_1:1~8,256,256,-1]",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_shape_range_lead_node) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=:[1~8,256,256,-1]",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_shape_range_more_node) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape_range=a:b:[1~8,256,256,-1]",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}


TEST_F(AtcCommonSTest, pb_op_precision_mode_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--op_precision_mode=st_run_data/not_exist",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_modify_mixlist_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--modify_mixlist=st_run_data/not_exist",
                  "--precision_mode=force_fp16",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_op_select_implmode_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--op_select_implmode=invalid",
                  "--optypelist_for_implmode=invalid",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_optypelist_for_implmode_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--op_select_implmode=invalid",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_framework_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=10", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_framework_caffe_fail) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=0", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_exceed_max_len) {
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string om_path(4097, 'a');
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_not_file) {
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output=st_run_data/";

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_tensorflow_format_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NC1HWC0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_caffe_format_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=0", // FrameworkType
                  "--input_format=NHWC",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_caffe_model_failed) {
  auto base_path = PathJoin(GetRunPath().c_str(), "temp/");
  Mkdir(base_path.c_str());

  mmSetEnv("ASCEND_OPP_PATH", base_path.c_str(), 1);

  auto test_so_path = PathJoin(GetRunPath().c_str(), "temp/framework");
  Mkdir(test_so_path.c_str());

  test_so_path = PathJoin(test_so_path.c_str(), "built-in");
  Mkdir(test_so_path.c_str());

  test_so_path = PathJoin(test_so_path.c_str(), "caffe");
  Mkdir(test_so_path.c_str());

  auto command = "touch " + test_so_path + "/lib_caffe_parser.so";
  system(command.c_str());

  auto om_path = PathJoin(base_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=0", // FrameworkType
                  "--weight=st_run_data/origin_model/add.pb",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
  unsetenv("ASCEND_OPP_PATH");
}

TEST_F(AtcCommonSTest, pb_log_level_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--log=invalid",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, mode_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_abnormal");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--mode=10",
                  "--out_nodes=add_test_1:0",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, single_op) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "singleop");
  std::string single_op = "--singleop=st_run_data/json/single_op/add_op.json";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(single_op.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--allow_hf32=true",
                  "--soc_version=Ascend310",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

// TEST_F(AtcCommonSTest, single_op_output_invalid) {
//   std::string single_op = "--singleop=st_run_data/json/single_op/add_op.json";

//   char *argv[] = {"atc",
//                   const_cast<char *>(single_op.c_str()),
//                   "--soc_version=Ascend310",
//                   };
//   auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
//   EXPECT_EQ(ret, -1);
//   ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
// }

TEST_F(AtcCommonSTest, single_op_op_precision_mode_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "singleop");
  std::string single_op = "--singleop=st_run_data/json/single_op/add_op.json";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(single_op.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=Ascend310",
                  "--op_precision_mode=st_run_data/not_exist",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, single_op_modify_mixlist_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "singleop");
  std::string single_op = "--singleop=st_run_data/json/single_op/add_op.json";
  std::string output_arg = "--output="+om_path;

  char *argv[] = {"atc",
                  const_cast<char *>(single_op.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--soc_version=Ascend310",
                  "--modify_mixlist=st_run_data/not_exist",
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_is_input_adjust_hw_layout_invalid) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=Placeholder_1",
                  "--is_input_adjust_hw_layout=invald",
                  "--is_output_adjust_hw_layout=true",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_fp16_nodes_not_exist) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=invalid",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_model_input_fp16_nodes_not_data) {
  ReInitGe();
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--out_nodes=add_test_1:0",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  "--input_fp16_nodes=add_test_1",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_negative) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:-1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_float) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1.1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_node_not_exist) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=invalid:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_content_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=,:",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_type_not_data) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=add_test_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_not_digit) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:a,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_input_shape_exceed) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:2147483648,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_type_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=invalid",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_type_node_not_exist) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=invalid:0:FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_type_content_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=invalid:FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_type_not_digit) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=invalid:a:FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, pb_output_type_port_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--output_type=invalid:-1:FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, virtual_type_invalid) {
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_invalid");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend310",
                  "--virtual_type=2",
                  "--output_type=invalid:-1:FP32",
                  "--out_nodes=add_test_1:0",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  };
  DUMP_GRAPH_WHEN("PreRunBegin")
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, SingCheck_Param_Failed) {
  char *argv[] = {"atc", "--singleop=add_int.json", "--output=./",
                  "--display_model_info=1", "--soc_version=\"Ascend310\""};
  // --singleop与--display_model_info参数冲突
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, -1);

  char *argv1[] = {"atc", "--singleop=add_int.json", "--output=",
                  "--display_model_info=0", "--soc_version=\"Ascend310\""};
  // --singleop中--output参数必选
  ret = main_impl(sizeof(argv1) / sizeof(argv1[0]), argv1);
  EXPECT_EQ(ret, -1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, GeFlags_param_ok01) {
  char *argv[] = {"atc",
                  "--virtual_type=0"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_ok02) {
  char *argv[] = {"atc",
                  "--virtual_type=1"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_virtual_type, 1);
}

TEST_F(AtcCommonSTest, GeFlags_param_ok03) {
  char *argv[] = {"atc",
                  "--model=model_value"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_model, "model_value");
}

TEST_F(AtcCommonSTest, GeFlags_param_ok04) {
  char *argv[] = {"atc",
                  "--model",
                  "model_value"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_model, "model_value");
}

TEST_F(AtcCommonSTest, GeFlags_param_err01) {
  char *argv[] = {"atc", "--dump_mode=3"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_err02) {
  char *argv[] = {"atc", "--status_check=3"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_err03) {
  char *argv[] = {"atc", "--op_compiler_cache_mode=\"atc\""};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_err04) {
  char *argv[] = {"atc", "--framework=6"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_err05) {
  char *argv[] = {"atc", "--op_debug_level=3.6"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_help01) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help02) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "-help"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help03) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "-h"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help04) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=true"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help05) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=True"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help06) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=T"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help07) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=y"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help08) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=yes"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help09) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=1"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, true);
}

TEST_F(AtcCommonSTest, GeFlags_param_help10) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=false"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_help, false);
}

TEST_F(AtcCommonSTest, GeFlags_param_help11) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=f"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_help, false);
}

TEST_F(AtcCommonSTest, GeFlags_param_help12) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=n"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_help, false);
}

TEST_F(AtcCommonSTest, GeFlags_param_help13) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=no"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_help, false);
}

TEST_F(AtcCommonSTest, GeFlags_param_help14) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=0"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
  EXPECT_EQ(FLAGS_help, false);
}

TEST_F(AtcCommonSTest, GeFlags_param_help15) {
  FLAGS_help = false;
  char *argv[] = {"atc",
                  "--help=invalid_bool"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  EXPECT_EQ(FLAGS_help, false);
}

TEST_F(AtcCommonSTest, GeFlags_param_include_dash) {
  char *argv[] = {"atc",
                  "--virtual-type=0"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_param_single_minus) {
  char *argv[] = {"atc",
                  "-virtual_type=0"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_flag_value_empty01) {
  char *argv[] = {"atc",
                  "--virtual_type="};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_flag_value_empty02) {
  char *argv[] = {"atc",
                  "--model="};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_EQ(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_no_flag_value) {
  char *argv[] = {"atc",
                  "--virtual_type"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_data_type_error) {
  char *argv[] = {"atc",
                  "--virtual_type=string_value"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_flag_name_error01) {
  char *argv[] = {"atc",
                  "--virtual_type_err=0"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_flag_name_error02) {
  char *argv[] = {"atc",
                  "--virtual_type_err"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_non_option_parameter01) {
  char *argv[] = {"atc",
                  "virtual_type=0"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_non_option_parameter02) {
  char *argv[] = {"atc",
                  "virtual_type=0",
                  "--mode=0",
                  "--framework=5"};
  int32_t ret = ge::flgs::ParseCommandLine(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_mode_1_framework_error) {
  char *argv[] = {"atc",
                  "--mode=1",
                  "--framework=1",};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlagsFrameworkCaffe_Fail_UnsupportedVersion) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=0",
                  "--weight=st_run_data/origin_model/add.pb",
                  "--soc_version=Ascend910_9391"};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_framework_0_weight_error) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=0",
                  "--weight=***",
                  "--soc_version=\"Ascend310\""};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_framework_0_weight_none) {
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=0",
                  "--soc_version=\"Ascend310\""};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_framework_3_weight_warn) {
  std::string weight = "--weight=st_run_data/origin_model/add.pb";
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=3",
                  const_cast<char *>(weight.c_str()),
                  "--soc_version=\"Ascend310\""};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_framework_5_weight_warn) {
  std::string weight = "--weight=st_run_data/origin_model/add.pb";
  char *argv[] = {"atc",
                  "--mode=0",
                  "--framework=5",
                  const_cast<char *>(weight.c_str()),
                  "--soc_version=\"Ascend310\""};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_no_param_framework_error) {
  char *argv[] = {"atc"};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_singleop_framework_error) {
  char *argv[] = {"atc"
                  "--singleop=op.json",
                  "--framework=5"};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_singleop_mode_error) {
  char *argv[] = {"atc"
                  "--singleop=op.json",
                  "--mode=1"};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, GeFlags_singleop_insertopconf_error) {
  char *argv[] = {"atc"
                  "--singleop=op.json",
                  "--insert_op_conf=op.cfg"};
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
}

TEST_F(AtcCommonSTest, distribute_model_1980_failed) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1980_invalid.json";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--input_format=NCHW",
                  "--soc_version=Ascend910",
                  "--output_type=FP32",
                  "--input_shape=Placeholder_1:1,256,256,3",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_1980) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1980.json";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_helper) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_build) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_build_params_invalid) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=2",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_without_parrallel_param_invalid) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--enable_graph_parallel=100",
                  "--log=error",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_without_parrallel_json_failed) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string model_arg = "--model=st_run_data/origin_model/add.pb";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(model_arg.c_str()),
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--enable_graph_parallel=1",
                  "--log=error",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_without_shared_dir_failed) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });

  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

namespace {
const std::string tp_relation_str = R"({
  "deploy_config" :[
    {
      "submodel_name":"model1",
      "deploy_device_id_list":"0:0:0"
    },
    {
      "submodel_name":"model2",
      "deploy_device_id_list":"0:0:1"
    }
  ],
  "model_name_to_instance_id":[
    {
      "submodel_name":"model1",
      "model_instance_id":0
    },
    {
      "submodel_name":"model2",
      "model_instance_id":1
    }
  ],
  "comm_group":[{
    "group_name":"tp_group_name_0",
    "group_rank_list":"[0,1]"
  }],
  "rank_table":[
  {
    "rank_id":0,
    "model_instance_id":0
  },
  {
    "rank_id":1,
    "model_instance_id":1
  }
  ]
}
)";
const std::string err_relation_str = R"({
  "deploy_config" :[
    {
      "submodel_name":"model1",
      "deploy_device_id_list":"0:0:0"
    },
    {
      "submodel_name":"model2",
      "deploy_device_id_list":"0:0:1"
    },
  ]
}
)";
  Graph MakeGraph() {
    auto sub_data_1 = OP_CFG(DATA).Attr("index", 0)
                                  .TensorDesc(FORMAT_NCHW, DT_FLOAT, {-1, 1, 1, 1});
    auto sub_net_output = OP_CFG(NETOUTPUT).TensorDesc(FORMAT_NCHW, DT_FLOAT, {1, 1, 1, 1});
    DEF_GRAPH(g1) {
      CHAIN(NODE("sub_data_1", sub_data_1)->EDGE(0, 0)->NODE("sub_net_output", sub_net_output));
    };
    return ToGeGraph(g1);
  }
  const std::string kTpRelation = "./relation.json";
const std::string pp_relation_str = R"({
  "deploy_config" :[
    {
      "submodel_name":"model1",
      "deploy_device_id_list":"0:0:0"
    },
    {
      "submodel_name":"model2",
      "deploy_device_id_list":"0:0:1"
    }
  ],
  "model_name_to_instance_id":[
    {
      "submodel_name":"model1",
      "model_instance_id":0
    },
    {
      "submodel_name":"model2",
      "model_instance_id":1
    }
  ],
  "model_relation":[
    {
      "edge_type":"flow",
      "edge_src":"-1:0",
      "edge_dst":"0:0",
      "attrs":{}
    },
    {
      "edge_type":"flow",
      "edge_src":"0:1",
      "edge_dst":"1:0",
      "attrs":{}
    },
    {
      "edge_type":"flow",
      "edge_src":"1:0",
      "edge_dst":"-1:0",
      "attrs":{}
    }
  ]
}
)";
const std::string kPpRelation = "./relation.json";
}

TEST_F(AtcCommonSTest, distribute_model_multiple_invalids) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "model1";
  std::string model_2 = shared_dir + "model2";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  remove(model_2.c_str());
  system(("mkdir -p " + shared_dir).c_str());
  system(("touch " + model_1).c_str());
  system(("touch " + model_2).c_str());

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  std::ofstream err_json(kPpRelation.c_str());
  err_json << err_relation_str;
  err_json.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  remove(kPpRelation.c_str());
  remove(model_1.c_str());
  remove(model_2.c_str());
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_multiple_air_graphs) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "model1";
  std::string model_2 = shared_dir + "model2";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  remove(model_2.c_str());
  system(("mkdir -p " + shared_dir).c_str());
  auto graph = MakeGraph();
  auto graph1 = MakeGraph();
  graph.SaveToFile(model_1.c_str());
  graph1.SaveToFile(model_2.c_str());
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  std::ofstream pp_json(kPpRelation.c_str());
  pp_json << pp_relation_str;
  pp_json.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=1", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  remove(kPpRelation.c_str());
  remove(model_1.c_str());
  remove(model_2.c_str());
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_multiple_pb_graphs_empty_related_name) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "submodel0";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));
  system(("mkdir -p " + shared_dir).c_str());
  system(("cp st_run_data/origin_model/add.pb " + model_1).c_str());
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  const std::string kTpRelationErr0="./relation.json";
  const std::string tp_relation_err_str1 = R"({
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
  std::ofstream tp_json_err1(kTpRelationErr0.c_str());
  tp_json_err1 << tp_relation_err_str1;
  tp_json_err1.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  "--log=error",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  remove(kTpRelationErr0.c_str());
  remove(model_1.c_str());
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_multiple_pb_graphs_file_invliad) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "submodel0";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));
  system(("mkdir -p " + shared_dir).c_str());
  system(("cp st_run_data/origin_model/add.pb " + model_1).c_str());
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  const std::string kTpRelationErr0="./relation.json";
  const std::string tp_relation_err_str1 = R"({
    "deploy_config" :[
      {
        "submodel_name":"submodel0",
        "deploy_device_id_list":"0:0:0:1:1"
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
  std::ofstream tp_json_err1(kTpRelationErr0.c_str());
  tp_json_err1 << tp_relation_err_str1;
  tp_json_err1.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  "--log=error",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  remove(kTpRelationErr0.c_str());
  remove(model_1.c_str());
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_multiple_pb_graphs_invalid_relation_type) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "submodel0";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));
  system(("mkdir -p " + shared_dir).c_str());
  system(("cp st_run_data/origin_model/add.pb " + model_1).c_str());
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  const std::string kTpRelationErr0="./relation.json";
  const std::string tp_relation_err_str1 = R"({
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
  std::ofstream tp_json_err1(kTpRelationErr0.c_str());
  tp_json_err1 << tp_relation_err_str1;
  tp_json_err1.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  "--log=error",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  remove(kTpRelationErr0.c_str());
  remove(model_1.c_str());
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_multiple_pb_graphs_invalid_relation_number) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "submodel0";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));
  system(("mkdir -p " + shared_dir).c_str());
  system(("cp st_run_data/origin_model/add.pb " + model_1).c_str());
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  const std::string kTpRelationErr0="./relation.json";
  const std::string tp_relation_err_str1 = R"({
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
        "edge_type":"flow",
        "edge_src":"-1:1:0",
        "edge_dst":"0:0",
        "attrs":{
          "depth":"3"
        }
      }
    ]
  }
  )";
  std::ofstream tp_json_err1(kTpRelationErr0.c_str());
  tp_json_err1 << tp_relation_err_str1;
  tp_json_err1.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  "--log=error",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  std::vector<std::string> src_graph_names;
  EXPECT_EQ(OfflineModelConfigParser::Instance().ParserOfflineModelConfig(kTpRelationErr0, src_graph_names),
            PARAM_INVALID);
  remove(kTpRelationErr0.c_str());
  remove(model_1.c_str());
  OfflineModelConfigParser::Instance().Reset();
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, distribute_model_multiple_pb_graphs) {
  std::vector<OpRegistrationData> registrationDatas = domi::OpRegistry::Instance()->registrationDatas;
  for (OpRegistrationData reg_data : registrationDatas) {
    if (reg_data.GetFrameworkType() == domi::TENSORFLOW) {
      (void)ge::OpRegistrationTbe::Instance()->Finalize(reg_data);
      (void)domi::OpRegistry::Instance()->Register(reg_data);
    }
  }
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  map<std::string, std::string> sess_options = ge::GetThreadLocalContext().GetAllSessionOptions();
  map<std::string, std::string> global_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  GE_MAKE_GUARD(recover_context_cfg, [&](){
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options.erase("ge.distributed_cluster_build");
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
    OfflineModelConfigParser::Instance().Reset();
  });
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  GE_MAKE_GUARD(recover_sess_cfg, [&sess_options](){
    GetThreadLocalContext().SetSessionOption(sess_options);
  });
  GE_MAKE_GUARD(recover_global_cfg, [&global_options](){
    GetThreadLocalContext().SetGlobalOption(global_options);
  });
  std::string shared_dir = "./shared_dir/";
  std::string model_1 = shared_dir + "model1";
  std::string model_2 = shared_dir + "model2";
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  remove(model_2.c_str());
  GetParserContext().default_out_nodes.push_back(std::make_pair("add_test_1", 0));
  system(("mkdir -p " + shared_dir).c_str());
  system(("cp st_run_data/origin_model/add.pb " + model_1).c_str());
  system(("cp st_run_data/origin_model/add.pb " + model_2).c_str());
  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  Mkdir(om_path.c_str());
  om_path = PathJoin(om_path.c_str(), "pb_common_1");
  std::string cluster_config = "--cluster_config=st_run_data/json/cluster_config/numa_config_1.json";
  std::string output_arg = "--output="+om_path;
  std::ofstream tp_json(kTpRelation.c_str());
  tp_json << tp_relation_str;
  tp_json.close();
  char *argv[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=1",
                  "--model_relation_config=./relation.json",
                  "--shard_model_dir=./shared_dir",
                  "--enable_graph_parallel=0",
                  const_cast<char *>(cluster_config.c_str())
                  };
  auto ret = main_impl(sizeof(argv)/sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  HcclOfflineOptionBuilder::Instance().Finalize();
  remove(kTpRelation.c_str());
  remove(model_1.c_str());
  remove(model_2.c_str());
  OfflineModelConfigParser::Instance().Reset();
  char *argv1[] = {"atc",
                  const_cast<char *>(output_arg.c_str()),
                  "--framework=3", // FrameworkType
                  "--soc_version=Ascend910",
                  "--distributed_cluster_build=0",
                  "--model_relation_config=",
                  "--shard_model_dir=",
                  "--enable_graph_parallel=0",
                  const_cast<char *>(cluster_config.c_str())
                  };
  (void)main_impl(sizeof(argv1)/sizeof(argv1[0]), argv1);
  ReInitGe(); // the main_impl will call GEFinalize, so re-init after call it
}

TEST_F(AtcCommonSTest, CheckDisplayModelInfo_Failed) {
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 0);
  ReInitGe();

  auto om_path = PathJoin(GetRunPath().c_str(), "temp");
  om_path = PathJoin(om_path.c_str(), "ms_1_linux_x86_64");

  // test convert to json
  std::string om_arg = "--om=" + om_path + ".om";
  std::string json_arg = "--json="+om_path+".json";

  char *argv[] = {"atc",
                  "--mode=6",
                  "--framework=3",
                  const_cast<char *>(om_arg.c_str()),
                  const_cast<char *>(json_arg.c_str()),
                  "--dump_mode=1"

  };
  int32_t ret = main_impl(sizeof(argv) / sizeof(argv[0]), argv);
  EXPECT_NE(ret, 0);
  ReInitGe();
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 0);
}
}
