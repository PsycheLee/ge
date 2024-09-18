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
#include "fcntl.h"
#include "fe_llt_utils.h"
#define protected public
#define private public
#include <graph/tensor.h>
#include "graph_optimizer/json_parser/tbe_sgt_json_parse.h"
#include "graph_optimizer/json_parser/tbe_json_parse_impl.h"
#include "common/fe_utils.h"
#include "common/fe_log.h"
#include "graph/ge_tensor.h"
#undef protected
#undef private

using namespace std;
using namespace fe;
using namespace ge;
using namespace nlohmann;

class STEST_FE_TBE_SGT_JSON_PARSER: public testing::Test
{
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_json_auto_thread_mix_aic_aiv)
{
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_tail.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(ret, fe::FAILED);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_Parse_parameters_success) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  vector<int64_t> dims = {1, 2, 3, 4};
  GeShape shape(dims);
  GeTensorDesc in_desc1(shape);
  in_desc1.SetFormat(FORMAT_NCHW);
  in_desc1.SetDataType(DT_FLOAT16);
  op_desc_ptr->AddInputDesc("x", in_desc1);

  vector<int64_t> tvm_workspace_sizes = {34, 34, 34, 34};
  op_desc_ptr->SetWorkspaceBytes(tvm_workspace_sizes);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_1.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_2.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmParameters();
  EXPECT_EQ(fe::SUCCESS, ret);

  std::vector<std::vector<int64_t>> dtype_int_list_vec;
  std::vector<std::vector<int64_t>> dtype_int_list_vec_check = {{10, 0, 9, 8},
                                                                {10, 0, 9, 8}};
  ge::AttrUtils::GetListListInt(op_desc_ptr, TBE_OP_THREAD_ATOMIC_DTYPES, dtype_int_list_vec);
  EXPECT_EQ(dtype_int_list_vec, dtype_int_list_vec_check);

  std::vector<std::vector<int64_t>> init_value_int64_list_vec;
  std::vector<std::vector<int64_t>> init_value_int64_list_vec_check = {{-1, -9223372036854775807, 4294967295},
                                                                       {-1, -9223372036854775807, 4294967295}};
  ge::AttrUtils::GetListListInt(op_desc_ptr, TBE_OP_THREAD_ATOMIC_INT64_VALUES, init_value_int64_list_vec);
  EXPECT_EQ(init_value_int64_list_vec, init_value_int64_list_vec_check);

  std::vector<std::vector<float>> init_value_float_list_vec;
  std::vector<std::vector<float>> init_value_float_list_vec_check = {{3.40282e+38},
                                                                     {3.40282e+38}};
  ge::AttrUtils::GetListListFloat(op_desc_ptr, TBE_OP_THREAD_ATOMIC_FLOAT_VALUES, init_value_float_list_vec);
  EXPECT_EQ(init_value_float_list_vec, init_value_float_list_vec_check);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_Parse_wsp_mode_success) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_1.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_2.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmWspMode();
  EXPECT_EQ(fe::SUCCESS, ret);

  vector<string> wsp_mode_vec;
  vector<string> wsp_mode_vec_check = {"folded", "unfolded"};
  ge::AttrUtils::GetListStr(op_desc_ptr, TBE_OP_THREAD_ATOMIC_WSP_MODE, wsp_mode_vec);
  EXPECT_EQ(wsp_mode_vec, wsp_mode_vec_check);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_ParseTvm_1_failed) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_failed_1.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_failed_1.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmBlockDim();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseBatchBindOnly();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmMagic();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmOldCoreType();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmModeInArgsFirstField();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(fe::FAILED, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_ParseTvm_0_success) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_suc.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_suc.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  // ratio is string, FFTS+ need clean
  ret = json_file_parse.ParseTvmTaskRatio();
  EXPECT_NE(fe::SUCCESS, ret);
  ret = json_file_parse.ParseConvCompressParameters();
  EXPECT_EQ(fe::SUCCESS, ret);
  ret = json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(fe::SUCCESS, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_ParseTvm_0_workspace_type_fail) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_suc.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_failed_3.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(fe::FAILED, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_ParseTvm_0_workspace_num_fail) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_suc.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_failed_1.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(fe::FAILED, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_GetWorkspaceAtomicFlagAndOutputIndexFlag) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  std::vector<int64_t> parameters_index = {1, 2, 3};
  size_t workspace_num = 1;
  size_t input_num = 1;
  size_t output_num = 1;
  std::vector<int64_t> cur_output_index;
  int64_t workspace_atomic_flag;
  bool output_index_flag = false;
  json_file_parse.GetWorkspaceAtomicFlagAndOutputIndexFlag(parameters_index, workspace_num, input_num, output_num,
                                                           cur_output_index, workspace_atomic_flag, output_index_flag);
  EXPECT_EQ(true, output_index_flag);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_PackageTvmJsonInfo) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(fe::SUCCESS, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_parse_tvm_faield) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
          {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_failed.json"),
           CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_failed.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmBlockDim();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseBatchBindOnly();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmMagic();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmTaskRatio();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmModeInArgsFirstField();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmWorkSpace();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseTvmParameters();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseConvCompressParameters();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseWeightRepeat();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseOpParaSize();
  EXPECT_EQ(fe::FAILED, ret);
  ret = json_file_parse.ParseOpKBHitrate();
  EXPECT_EQ(fe::FAILED, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_Parse_magic_failed) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
      {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_3.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmMagic();
  EXPECT_EQ(fe::SUCCESS, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_Parse_magic_success) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
      {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_1.json"),
       CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_2.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseTvmMagic();
  EXPECT_EQ(fe::SUCCESS, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, case_parse_kbhit_failed) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
      {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_1.json"),
       CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sgt_success_2.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  ret = json_file_parse.ParseOpKBHitrate();
  EXPECT_EQ(fe::FAILED, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, cast_PackageTvmBinFile_suc) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results =
      {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json"),
       CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json")};
  json_file_parse.json_parse_impl_vec_.resize(compile_results.size());
  for (size_t i = 0; i < compile_results.size(); i++) {
    json_file_parse.json_parse_impl_vec_[i] = std::unique_ptr<TbeJsonFileParseImpl>(new TbeJsonFileParseImpl());
    json_file_parse.json_parse_impl_vec_[i]->Initialize(compile_results[i].json_file_path, compile_results[i].json_ptr, compile_results[i].bin_ptr);
  }

  Status ret = json_file_parse.ParseTvmKernelName();
  ret = json_file_parse.PackageTvmBinFile();
  if ((op_desc_ptr->HasAttr(op_desc_ptr->GetName() + kKernelName)) &&
      (op_desc_ptr->HasAttr(ge::ATTR_NAME_TBE_KERNEL_NAME_FOR_LOAD))) {
    ret = fe::FAILED;
  }
  EXPECT_EQ(fe::SUCCESS, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, cast_PackageTvmBinFile_failed) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);

  vector<CompileResultInfo> compile_results =
      {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json"),
       CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json")};
  json_file_parse.json_parse_impl_vec_.resize(compile_results.size());
  for (size_t i = 0; i < compile_results.size(); i++) {
    json_file_parse.json_parse_impl_vec_[i] = std::unique_ptr<TbeJsonFileParseImpl>(new TbeJsonFileParseImpl());
    json_file_parse.json_parse_impl_vec_[i]->Initialize(compile_results[i].json_file_path, compile_results[i].json_ptr, compile_results[i].bin_ptr);
  }

  Status ret = json_file_parse.PackageTvmBinFile();
  EXPECT_EQ(fe::FAILED, ret);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, parse_globle_workspace_status_success) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);

  vector<vector<TbeJsonFileParseImpl>> json_parser_vec;
  vector<TbeJsonFileParseImpl> json_parser;
  TbeJsonFileParseImpl tbe_json_file_parse_impl;
  vector<CompileResultInfo> compile_results =
      {CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json"),
       CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_9a43f1_non_tail_mix_aic.json")};
  Status ret = tbe_json_file_parse_impl.Initialize(compile_results[0].json_file_path);
  KeyGlobalWorkspaceSpecWorkspace global_work_space{0, 0};
  ret = tbe_json_file_parse_impl.ParseGlobleWorkspaceStatus(global_work_space);

  EXPECT_EQ(fe::SUCCESS, ret);
}
TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, parse_new_mix_1_2_json) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results = {
      CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_new_mix.json"),
      CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_new_mix.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  EXPECT_EQ(fe::SUCCESS, ret);
  std::vector<int32_t> task_ratios;
  (void)ge::AttrUtils::GetListInt(op_desc_ptr, kThreadTaskRadio, task_ratios);
  std::vector<int32_t> expect_radios = {2, 2};
  EXPECT_EQ(task_ratios, expect_radios);

  std::vector<std::string> core_types;
  (void)ge::AttrUtils::GetListStr(op_desc_ptr, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_types);
  std::vector<std::string> expect_core_types = {"MIX_AIC", "MIX_AIC"};
  EXPECT_EQ(core_types, expect_core_types);

  std::vector<std::string> kernel_prefix_list;
  (void)ge::AttrUtils::GetListStr(op_desc_ptr, kKernelNamesPrefix, kernel_prefix_list);
  std::vector<std::string> ex_list = {"_mix_enhanced"};
  EXPECT_EQ(kernel_prefix_list, ex_list);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, parse_new_mix_0_1_json) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results = {
      CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_new_mix_0_1.json"),
      CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_new_mix_0_1.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  EXPECT_EQ(fe::SUCCESS, ret);
  std::vector<int32_t> task_ratios;
  (void)ge::AttrUtils::GetListInt(op_desc_ptr, kThreadTaskRadio, task_ratios);
  std::vector<int32_t> expect_radios = {0, 0};
  EXPECT_EQ(task_ratios, expect_radios);

  std::vector<std::string> core_types;
  (void)ge::AttrUtils::GetListStr(op_desc_ptr, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_types);
  std::vector<std::string> expect_core_types = {"MIX_AIV", "MIX_AIV"};
  EXPECT_EQ(core_types, expect_core_types);

  std::vector<std::string> kernel_prefix_list;
  (void)ge::AttrUtils::GetListStr(op_desc_ptr, kKernelNamesPrefix, kernel_prefix_list);
  std::vector<std::string> ex_list = {"_mix_enhanced"};
  EXPECT_EQ(kernel_prefix_list, ex_list);
}

TEST_F(STEST_FE_TBE_SGT_JSON_PARSER, parse_new_mix_1_0_json) {
  OpDescPtr op_desc_ptr = make_shared<ge::OpDesc>("Sigmoid", "sigmoid");
  ffts::ThreadSliceMap thread_slice_map;
  thread_slice_map.slice_instance_num = 2;
  ffts::ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ffts::ThreadSliceMap>(thread_slice_map);
  op_desc_ptr->SetExtAttr(ffts::kAttrSgtStructInfo, thread_slice_map_ptr);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  NodePtr node = graph->AddNode(op_desc_ptr);
  TbeSgtJsonFileParse json_file_parse(*node);
  vector<CompileResultInfo> compile_results = {
      CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_new_mix_1_0.json"),
      CompileResultInfo(GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ffts/json/te_sigmoid_new_mix_1_0.json")};
  Status ret = json_file_parse.PackageTvmJsonInfo(compile_results);
  EXPECT_EQ(fe::SUCCESS, ret);
  std::vector<int32_t> task_ratios;
  (void)ge::AttrUtils::GetListInt(op_desc_ptr, kThreadTaskRadio, task_ratios);
  std::vector<int32_t> expect_radios = {0, 0};
  EXPECT_EQ(task_ratios, expect_radios);

  std::vector<std::string> core_types;
  (void)ge::AttrUtils::GetListStr(op_desc_ptr, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_types);
  std::vector<std::string> expect_core_types = {"MIX_AIC", "MIX_AIC"};
  EXPECT_EQ(core_types, expect_core_types);

  std::vector<std::string> kernel_prefix_list;
  (void)ge::AttrUtils::GetListStr(op_desc_ptr, kKernelNamesPrefix, kernel_prefix_list);
  std::vector<std::string> ex_list = {"_mix_enhanced"};
  EXPECT_EQ(kernel_prefix_list, ex_list);
}
