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
#include "external/ge/ge_api.h"
#include "graph/compute_graph.h"
#include "framework/common/types.h"
#include "graph/ge_local_context.h"
#include "common/dump/exception_dumper.h"
#include "macro_utils/dt_public_unscope.h"

#include "ge_graph_dsl/graph_dsl.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "framework/ge_runtime_stub/include/stub/gert_runtime_stub.h"
#include "common/debug/ge_log.h"
#include "runtime/subscriber/global_dumper.h"

namespace ge {
namespace {
bool CheckLogExpected(std::vector<gert::OneLog> &logs, const std::string &expect_log) {
  for (auto &onelog : logs) {
    std::string content = onelog.content;
    if (content.find(expect_log) != std::string::npos) {
      return true;
    }
  }
  return false;
}
void CheckLogPart1(std::vector<gert::OneLog> &logs) {
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] node_name:Save, node_type:Save, stream_id:2, task_id:1"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] block_dim:"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] workspace_bytes:"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] workspace_addrs:"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] all attrs"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] dev_func"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] tvm_magic"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] kernel_info"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] tiling_key"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] tiling_data"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] args after execute"));
}

void CheckLogAll(std::vector<gert::OneLog> &logs) {
  CheckLogPart1(logs);
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] input:0;shape:[1];format:NCHW;dtype:DT_FLOAT"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] output:0;shape:[1];format:NCHW;dtype:DT_FLOAT"));
  EXPECT_TRUE(CheckLogExpected(logs, "[AIC_INFO] args before execute"));
}
}
class STEST_exception_dumper : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() override {
    remove("valid_path");
  }
};

TEST_F(STEST_exception_dumper, dump_exception_info) {
  const char_t * const kEnvRecordPath = "NPU_COLLECT_PATH";
  char_t npu_collect_path[MMPA_MAX_PATH] = "valid_path";
  mmSetEnv(kEnvRecordPath, &npu_collect_path[0U], MMPA_MAX_PATH);
  rtExceptionInfo exception_info = {1, 2, 3, 4, 5};
  std::vector<rtExceptionInfo> exception_infos = { exception_info };

  std::vector<uint8_t> input_stub(8);
  std::vector<uint8_t> output_stub(8);
  std::vector<void *> mock_arg{input_stub.data(), output_stub.data()};

  OpDescInfo op_desc_info;
  op_desc_info.op_name = "Save";
  op_desc_info.op_type = "Save";
  op_desc_info.id.task_id = 1;
  op_desc_info.id.stream_id = 2;
  op_desc_info.id.device_id = 4;
  op_desc_info.args = reinterpret_cast<uintptr_t>(mock_arg.data());
  op_desc_info.imply_type = static_cast<uint32_t>(domi::ImplyType::TVM);
  op_desc_info.input_format = {FORMAT_NCHW};
  op_desc_info.input_shape = {{1}};
  op_desc_info.input_data_type = {DT_FLOAT};
  op_desc_info.input_addrs = {nullptr};
  op_desc_info.input_size = {2};
  op_desc_info.output_format = {FORMAT_NCHW};
  op_desc_info.output_shape = {{1}};
  op_desc_info.output_data_type = {DT_FLOAT};
  op_desc_info.output_addrs = {nullptr};
  op_desc_info.space_addrs = {nullptr};
  op_desc_info.workspace_bytes = {0};
  op_desc_info.output_size = {2};
  op_desc_info.args_before_execute = "args before execute";
  op_desc_info.tiling_data = "test test test";
  ExceptionDumper exception_dumper;
  exception_dumper.op_desc_info_ = { op_desc_info };
  gert::GertRuntimeStub runtime_stub;
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  exception_dumper.DumpExceptionInfo(exception_infos);
  CheckLogAll(runtime_stub.GetSlogStub().GetLogs());
  unsetenv(kEnvRecordPath);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(STEST_exception_dumper, save_dump_info_and_get_exception_info) {
  const char_t * const kEnvRecordPath = "NPU_COLLECT_PATH";
  char_t npu_collect_path[MMPA_MAX_PATH] = "valid_path";
  mmSetEnv(kEnvRecordPath, &npu_collect_path[0U], MMPA_MAX_PATH);
  ExceptionDumper exception_dumper;
  ExtraOpInfo extra_dump_info{};
  auto op_desc = MakeShared<OpDesc>();
  ASSERT_NE(op_desc, nullptr);
  op_desc->SetName("Save");
  op_desc->SetType("Save");
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, 1);
  (void)AttrUtils::SetInt(op_desc, TVM_ATTR_NAME_BLOCKDIM, 2);
  (void)AttrUtils::SetStr(op_desc, op_desc->GetName() + "_kernelname", "_kernelname");
  (void)AttrUtils::SetStr(op_desc, TVM_ATTR_NAME_MAGIC, "tvm_magic");
  std::vector<uint8_t> input_stub(8);
  std::vector<uint8_t> output_stub(8);
  std::vector<void *> mock_arg{input_stub.data(), output_stub.data()};
  extra_dump_info.args = reinterpret_cast<uintptr_t>(mock_arg.data());
  extra_dump_info.input_addrs = {nullptr};
  extra_dump_info.output_addrs = {nullptr};
  extra_dump_info.tiling_data = "test test test";
  ge::OpDescInfoId id(1, 2, 4);
  exception_dumper.SaveDumpOpInfo(op_desc, extra_dump_info, id, false);
  exception_dumper.SaveDumpOpInfo(op_desc, extra_dump_info, id, false);
  rtExceptionInfo exception_info = {1, 2, 3, 4, 5};
  std::vector<rtExceptionInfo> exception_infos = { exception_info };
  gert::GertRuntimeStub runtime_stub;
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  exception_dumper.DumpExceptionInfo(exception_infos);
  CheckLogPart1(runtime_stub.GetSlogStub().GetLogs());
  unsetenv(kEnvRecordPath);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(STEST_exception_dumper, save_dump_info_and_get_exception_info_ffts_plus) {
  const char_t * const kEnvRecordPath = "NPU_COLLECT_PATH";
  char_t npu_collect_path[MMPA_MAX_PATH] = "valid_path";
  mmSetEnv(kEnvRecordPath, &npu_collect_path[0U], MMPA_MAX_PATH);
  ExceptionDumper exception_dumper;
  ExtraOpInfo extra_dump_info{};
  auto op_desc = MakeShared<OpDesc>();
  ASSERT_NE(op_desc, nullptr);
  op_desc->SetName("Save");
  op_desc->SetType("Save");
  (void)AttrUtils::SetInt(op_desc, "current_context_id", 2);
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, 1);
  (void)AttrUtils::SetInt(op_desc, TVM_ATTR_NAME_BLOCKDIM, 2);
  (void)AttrUtils::SetStr(op_desc, op_desc->GetName() + "_kernelname", "_kernelname");
  (void)AttrUtils::SetStr(op_desc, TVM_ATTR_NAME_MAGIC, "tvm_magic");
  std::vector<uint8_t> input_stub(8);
  std::vector<uint8_t> output_stub(8);
  std::vector<void *> mock_arg{input_stub.data(), output_stub.data()};
  extra_dump_info.args = reinterpret_cast<uintptr_t>(mock_arg.data());
  extra_dump_info.input_addrs = {nullptr};
  extra_dump_info.output_addrs = {nullptr};
  extra_dump_info.tiling_data = "test test test";
  OpDescInfoId op_id1{1, 2, 3, 5, 4};
  OpDescInfoId op_id2{1, 2, 3, 5, 2};
  exception_dumper.SaveDumpOpInfo(op_desc, extra_dump_info, op_id1, false);
  exception_dumper.SaveDumpOpInfo(op_desc, extra_dump_info, op_id2, false);
  rtExceptionInfo exception_info = {1, 2, 3, 4, 5};
  exception_info.expandInfo.type = RT_EXCEPTION_FFTS_PLUS;
  exception_info.expandInfo.u.fftsPlusInfo.contextId = 3;
  exception_info.expandInfo.u.fftsPlusInfo.threadId = 5;
  std::vector<rtExceptionInfo> exception_infos = { exception_info };
  gert::GertRuntimeStub runtime_stub;
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  exception_dumper.DumpExceptionInfo(exception_infos);
  CheckLogPart1(runtime_stub.GetSlogStub().GetLogs());
  unsetenv(kEnvRecordPath);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(STEST_exception_dumper, dump_exception_info_to_long_path) {
  const char_t * const kEnvRecordPath = "NPU_COLLECT_PATH";
  char_t npu_collect_path[MMPA_MAX_PATH] = "valid_path";

  mmSetEnv(kEnvRecordPath, &npu_collect_path[0U], MMPA_MAX_PATH);
  rtExceptionInfo exception_info = {1, 2, 3, 4, 5};
  std::vector<rtExceptionInfo> exception_infos = { exception_info };

  std::vector<uint8_t> input_stub(8);
  std::vector<uint8_t> output_stub(8);
  std::vector<void *> mock_arg{input_stub.data(), output_stub.data()};

  OpDescInfo op_desc_info;
  op_desc_info.op_name = "Save" + std::string(260, 'c');
  op_desc_info.op_type = "Save";
  op_desc_info.id.task_id = 1;
  op_desc_info.id.stream_id = 2;
  op_desc_info.args = reinterpret_cast<uintptr_t>(mock_arg.data());
  op_desc_info.imply_type = static_cast<uint32_t>(domi::ImplyType::TVM);
  op_desc_info.input_format = {FORMAT_NCHW};
  op_desc_info.input_shape = {{1}};
  op_desc_info.input_data_type = {DT_FLOAT};
  op_desc_info.input_addrs = {nullptr};
  op_desc_info.input_size = {2};
  op_desc_info.output_format = {FORMAT_NCHW};
  op_desc_info.output_shape = {{1}};
  op_desc_info.output_data_type = {DT_FLOAT};
  op_desc_info.output_addrs = {nullptr};
  op_desc_info.space_addrs = {nullptr};
  op_desc_info.workspace_bytes = {0};
  op_desc_info.output_size = {2};
  op_desc_info.args_before_execute = "args before execute";
  op_desc_info.tiling_data = "test test test";
  ExceptionDumper exception_dumper;
  exception_dumper.op_desc_info_ = { op_desc_info };
  gert::GertRuntimeStub runtime_stub;
  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  EXPECT_EQ(exception_dumper.DumpExceptionInfo(exception_infos), ge::SUCCESS);
  unsetenv(kEnvRecordPath);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(STEST_exception_dumper, dump_exception_constructor) {
  ExceptionDumper exception_dumper;
  EXPECT_EQ(exception_dumper.is_registered_, true);
  EXPECT_EQ(gert::GlobalDumper::GetInstance()->GetInnerExceptionDumpers().count(&exception_dumper), 1);
  ExceptionDumper exception_dumper1{false};
  EXPECT_EQ(exception_dumper1.is_registered_, false);
  EXPECT_EQ(gert::GlobalDumper::GetInstance()->GetInnerExceptionDumpers().count(&exception_dumper1), 0);
}
}  // namespace ge
