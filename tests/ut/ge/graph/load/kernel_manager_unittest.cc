/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "graph/load/model_manager/kernel_manager/kernel_manager.h"
#include "graph/load/model_manager/kernel_manager/kernel_handle_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/op_desc.h"
#include "graph/op_kernel_bin.h"
#include "proto/task.pb.h"
#include "framework/common/types.h"
#include "stub/runtime_stub_for_kernel_v2.h"
#include "graph/load/model_manager/model_manager.h"

#define private public
#include "graph/load/model_manager/kernel_manager/aicore_kernel_handle.h"
#include "graph/load/model_manager/kernel_manager/aicpu_kernel_handle.h"
#include "graph/load/model_manager/kernel_manager/cust_aicpu_kernel_handle.h"
#include "graph/load/model_manager/kernel_manager/tiling_device_kernel_handle.h"
#undef private

namespace ge {
class UtestKernelManager : public testing::Test {
 protected:
  void SetUp() {
    auto mock_runtime = std::make_shared<gert::RuntimeStubForKernelV2>();
    ge::RuntimeStub::Install(mock_runtime.get());
  }
  void TearDown() {
    RuntimeStub::UnInstall(nullptr);
  }
};

TEST_F(UtestKernelManager, test_aicore_kernel_register) {
  KernelManager kernel_manager;
  auto aicore_kernel_handle = kernel_manager.GetKernelHandle(KernelHandleType::kAicore);
  EXPECT_NE(aicore_kernel_handle, nullptr);
  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  task_def.mutable_kernel()->set_kernel_name("te_relu_123456");

  OpDescPtr op_desc = std::make_shared<ge::OpDesc>("relu", RELU);
  op_desc->SetStreamId(0);
  op_desc->SetId(0);
  AttrUtils::SetStr(op_desc, ATTR_NAME_KERNEL_BIN_ID, "te_relu_123456");
  const char relu_bin[] = "tbe_relu_kernel_bin_001";
  vector<char> buffer(relu_bin, relu_bin + strlen(relu_bin));
  OpKernelBinPtr relu_tbe_kernel_ptr = std::make_shared<OpKernelBin>("te_relu_123456", std::move(buffer));
  op_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, relu_tbe_kernel_ptr);
  (void)AttrUtils::SetStr(op_desc, TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");

  std::string aicore_key = aicore_kernel_handle->GenerateKey(task_def, op_desc, 0);
  EXPECT_EQ(aicore_key, "te_relu_123456_AicoreKernel");
  EXPECT_NE(aicore_kernel_handle->GetOrRegisterKernel(task_def, op_desc, aicore_key), nullptr);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_.size(), 1);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_[aicore_key], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicore_key].refer_cnt, 1);
  EXPECT_NE(aicore_kernel_handle->GetOrRegisterKernel(task_def, op_desc, aicore_key), nullptr);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_.size(), 1);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_[aicore_key], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicore_key].refer_cnt, 1);

  // 不同模型中的handle注册
  KernelManager kernel_manager_2;
  auto aicore_kernel_handle_2 = kernel_manager_2.GetKernelHandle(KernelHandleType::kAicore);
  std::string aicore_key_2 = aicore_kernel_handle->GenerateKey(task_def, op_desc, 0);
  EXPECT_EQ(aicore_key_2, aicore_key);
  EXPECT_EQ(aicore_kernel_handle_2->RegisterKernel(task_def, op_desc, aicore_key_2), SUCCESS);
  EXPECT_EQ(aicore_kernel_handle_2->local_refer_cnt_.size(), 1);
  EXPECT_EQ(aicore_kernel_handle_2->local_refer_cnt_[aicore_key], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicore_key].refer_cnt, 2);
  auto bin_handle = aicore_kernel_handle->FindKernel(aicore_key);
  EXPECT_NE(bin_handle, nullptr);
  auto func_handle = KernelHandleUtils::GetFuncHandle(bin_handle, "te_relu_123456");
  EXPECT_NE(func_handle, nullptr);
  // 卸载一个模型
  EXPECT_EQ(kernel_manager.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicore_key].refer_cnt, 1);
  EXPECT_EQ(kernel_manager_2.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 0);
}

TEST_F(UtestKernelManager, test_aicore_kernel_with_atomic_register_and_get_func) {
  KernelManager kernel_manager;
  auto aicore_kernel_handle = kernel_manager.GetKernelHandle(KernelHandleType::kAicore);
  EXPECT_NE(aicore_kernel_handle, nullptr);
  domi::TaskDef aicore_task_def;
  aicore_task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_ALL_KERNEL));
  aicore_task_def.mutable_kernel()->set_kernel_name("te_relu_123456");
  domi::TaskDef atomic_task_def;
  atomic_task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  atomic_task_def.mutable_kernel()->set_kernel_name("te_memset_123456");

  OpDescPtr op_desc = std::make_shared<ge::OpDesc>("relu", RELU);
  op_desc->SetStreamId(0);
  op_desc->SetId(0);
  AttrUtils::SetStr(op_desc, ATTR_NAME_KERNEL_BIN_ID, "te_relu_123456");
  const char relu_bin[] = "tbe_relu_kernel_bin_001";
  vector<char> buffer(relu_bin, relu_bin + strlen(relu_bin));
  OpKernelBinPtr relu_tbe_kernel_ptr = std::make_shared<OpKernelBin>("te_relu_123456", std::move(buffer));
  op_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, relu_tbe_kernel_ptr);
  AttrUtils::SetStr(op_desc, "relu_kernelname", "te_relu_123456");
  (void)AttrUtils::SetStr(op_desc, TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");

  AttrUtils::SetStr(op_desc, "_memset_kernel_bin_id", "te_memset_123456");
  const char atomic_aicore_bin[] = "memset_kernel_bin_001";
  vector<char> atomic_buffer(atomic_aicore_bin, atomic_aicore_bin + strlen(atomic_aicore_bin));
  OpKernelBinPtr atomic_tbe_kernel_ptr =
      std::make_shared<OpKernelBin>("te_memset_123456", std::move(atomic_buffer));
  std::string atomic_kernel_bin_attr = std::string("_atomic") + OP_EXTATTR_NAME_TBE_KERNEL;
  op_desc->SetExtAttr(atomic_kernel_bin_attr, atomic_tbe_kernel_ptr);
  AttrUtils::SetStr(op_desc, "relu_atomic_kernelname", "te_memset_123456");
  (void)AttrUtils::SetStr(op_desc, "_atomictvm_magic", "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  (void)ge::AttrUtils::SetBool(op_desc, ATTR_NAME_NEED_GENTASK_ATOMIC, true);
  AttrUtils::SetStr(op_desc, ATOMIC_ATTR_TBE_KERNEL_NAME, "te_memset_123456");

  std::string aicore_key = aicore_kernel_handle->GenerateKey(aicore_task_def, op_desc, 0);
  EXPECT_EQ(aicore_key, "te_relu_123456_AicoreKernel");
  EXPECT_EQ(aicore_kernel_handle->RegisterKernel(aicore_task_def, op_desc, aicore_key), SUCCESS);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_.size(), 1);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_[aicore_key], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicore_key].refer_cnt, 1);
  std::string atomic_key = aicore_kernel_handle->GenerateKey(atomic_task_def, op_desc, 0);
  EXPECT_EQ(atomic_key, "te_memset_123456_AicoreKernel");
  EXPECT_EQ(aicore_kernel_handle->RegisterKernel(atomic_task_def, op_desc, atomic_key), SUCCESS);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_.size(), 2);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_[aicore_key], 1);
  EXPECT_EQ(aicore_kernel_handle->local_refer_cnt_[atomic_key], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 2);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicore_key].refer_cnt, 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[atomic_key].refer_cnt, 1);
  auto aicore_bin_handle = aicore_kernel_handle->FindKernel(aicore_key);
  EXPECT_NE(aicore_bin_handle, nullptr);
  auto aicore_func_handle = KernelHandleUtils::GetFuncHandle(aicore_bin_handle, 0);
  EXPECT_NE(aicore_func_handle, nullptr);
  auto atomic_bin_handle = aicore_kernel_handle->FindKernel(atomic_key);
  EXPECT_NE(atomic_bin_handle, nullptr);
  auto atomic_func_handle = KernelHandleUtils::GetFuncHandle(atomic_bin_handle, "te_memset_123456");
  EXPECT_NE(atomic_func_handle, nullptr);
  EXPECT_EQ(kernel_manager.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 0);
}

TEST_F(UtestKernelManager, test_aicpu_kernel_register_and_get_func) {
  KernelManager kernel_manager;
  auto aicpu_kernel_handle = kernel_manager.GetKernelHandle(KernelHandleType::kAicpu);
  EXPECT_NE(aicpu_kernel_handle, nullptr);
  domi::TaskDef aicpu_task_def;
  aicpu_task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  aicpu_task_def.mutable_kernel()->set_so_name("libaicpu_kernels.so");
  aicpu_task_def.mutable_kernel()->set_kernel_name("RunCpuKernels");
  aicpu_task_def.mutable_kernel()->mutable_context()->set_kernel_type(static_cast<uint32_t>(ccKernelType::AI_CPU));

  domi::TaskDef tf_task_def;
  tf_task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL_EX));
  tf_task_def.mutable_kernel()->set_so_name("libtf_kernels.so");
  tf_task_def.mutable_kernel()->set_kernel_name("TfOperatorAPI");

  OpDescPtr op_desc0 = std::make_shared<ge::OpDesc>("relu", RELU);
  op_desc0->SetStreamId(0);
  op_desc0->SetId(0);

  OpDescPtr op_desc1 = std::make_shared<ge::OpDesc>("relu1", RELU);
  op_desc1->SetStreamId(0);
  op_desc1->SetId(1);

  OpDescPtr op_desc2 = std::make_shared<ge::OpDesc>("add", ADD);
  op_desc2->SetStreamId(0);
  op_desc2->SetId(1);

  OpDescPtr op_desc3 = std::make_shared<ge::OpDesc>("add1", ADD);
  op_desc3->SetStreamId(0);
  op_desc3->SetId(1);

  std::string aicpu_key0 = aicpu_kernel_handle->GenerateKey(aicpu_task_def, op_desc0, 0);
  EXPECT_EQ(aicpu_key0, "ReLU_libaicpu_kernels.so_AicpuKernel");
  std::string aicpu_key1 = aicpu_kernel_handle->GenerateKey(aicpu_task_def, op_desc1, 0);
  EXPECT_EQ(aicpu_key1, "ReLU_libaicpu_kernels.so_AicpuKernel");
  std::string aicpu_key2 = aicpu_kernel_handle->GenerateKey(aicpu_task_def, op_desc2, 0);
  EXPECT_EQ(aicpu_key2, "Add_libaicpu_kernels.so_AicpuKernel");
  std::string aicpu_key3 = aicpu_kernel_handle->GenerateKey(tf_task_def, op_desc3, 0);
  EXPECT_EQ(aicpu_key3, "Add_libtf_kernels.so_AicpuKernel");

  EXPECT_EQ(aicpu_kernel_handle->RegisterKernel(aicpu_task_def, op_desc0, aicpu_key0), SUCCESS);
  EXPECT_EQ(aicpu_kernel_handle->RegisterKernel(aicpu_task_def, op_desc1, aicpu_key1), SUCCESS);
  EXPECT_EQ(aicpu_kernel_handle->RegisterKernel(aicpu_task_def, op_desc2, aicpu_key2), SUCCESS);
  EXPECT_EQ(aicpu_kernel_handle->RegisterKernel(tf_task_def, op_desc3, aicpu_key3), SUCCESS);
  EXPECT_EQ(aicpu_kernel_handle->local_refer_cnt_.size(), 3);
  EXPECT_EQ(aicpu_kernel_handle->local_refer_cnt_[aicpu_key0], 2);
  EXPECT_EQ(aicpu_kernel_handle->local_refer_cnt_[aicpu_key2], 1);
  EXPECT_EQ(aicpu_kernel_handle->local_refer_cnt_[aicpu_key3], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 3);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicpu_key0].refer_cnt, 2);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicpu_key2].refer_cnt, 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[aicpu_key3].refer_cnt, 1);

  auto aicpu_bin_handle0 = aicpu_kernel_handle->FindKernel(aicpu_key0);
  EXPECT_NE(aicpu_bin_handle0, nullptr);
  auto aicpu_func_handle0 = KernelHandleUtils::GetFuncHandle(aicpu_bin_handle0, "Relu");
  EXPECT_NE(aicpu_func_handle0, nullptr);
  auto aicpu_bin_handle1 = aicpu_kernel_handle->FindKernel(aicpu_key1);
  EXPECT_NE(aicpu_bin_handle1, nullptr);
  auto aicpu_bin_handle2 = aicpu_kernel_handle->FindKernel(aicpu_key2);
  EXPECT_NE(aicpu_bin_handle2, nullptr);
  auto aicpu_func_handle2 = KernelHandleUtils::GetFuncHandle(aicpu_bin_handle2, "Add");
  EXPECT_NE(aicpu_func_handle2, nullptr);
  auto aicpu_bin_handle3 = aicpu_kernel_handle->FindKernel(aicpu_key3);
  EXPECT_NE(aicpu_bin_handle3, nullptr);
  auto aicpu_func_handle3 = KernelHandleUtils::GetFuncHandle(aicpu_bin_handle3, "Add");
  EXPECT_NE(aicpu_func_handle3, nullptr);

  EXPECT_EQ(kernel_manager.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 0);
}

TEST_F(UtestKernelManager, test_cust_aicpu_kernel_register_and_get_func) {
  KernelManager kernel_manager;
  auto cust_aicpu_kernel_handle = kernel_manager.GetKernelHandle(KernelHandleType::kCustAicpu);
  EXPECT_NE(cust_aicpu_kernel_handle, nullptr);
  domi::TaskDef cust_aicpu_task_def0;
  cust_aicpu_task_def0.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  cust_aicpu_task_def0.mutable_kernel()->set_so_name("libcust_cpu_kernels.so");
  cust_aicpu_task_def0.mutable_kernel()->set_kernel_name("RunCpuKernels");
  cust_aicpu_task_def0.mutable_kernel()->mutable_context()->set_kernel_type(
      static_cast<uint32_t>(ccKernelType::CUST_AI_CPU));

  domi::TaskDef cust_aicpu_task_def1;
  cust_aicpu_task_def1.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  cust_aicpu_task_def1.mutable_kernel()->set_so_name("libcust_cpu_kernels_2.so");
  cust_aicpu_task_def1.mutable_kernel()->set_kernel_name("RunCpuKernels");
  cust_aicpu_task_def1.mutable_kernel()->mutable_context()->set_kernel_type(
      static_cast<uint32_t>(ccKernelType::CUST_AI_CPU));

  domi::TaskDef cust_aicpu_task_def2;
  cust_aicpu_task_def2.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  cust_aicpu_task_def2.mutable_kernel()->set_so_name("libcust_cpu_kernels_3.so");
  cust_aicpu_task_def2.mutable_kernel()->set_kernel_name("RunCpuKernels");
  cust_aicpu_task_def2.mutable_kernel()->mutable_context()->set_kernel_type(
      static_cast<uint32_t>(ccKernelType::CUST_AI_CPU));

  OpDescPtr op_desc0 = std::make_shared<ge::OpDesc>("relu", RELU);
  op_desc0->SetStreamId(0);
  op_desc0->SetId(0);
  const char relu_bin[] = "cust_aicpu_relu_kernel_bin_001";
  vector<char> buffer(relu_bin, relu_bin + strlen(relu_bin));
  const auto kernel_handle = std::make_shared<OpKernelBin>(op_desc0->GetName(), std::move(buffer));
  op_desc0->SetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, kernel_handle);

  OpDescPtr op_desc1 = std::make_shared<ge::OpDesc>("relu1", RELU);
  op_desc1->SetStreamId(0);
  op_desc1->SetId(1);
  vector<char> buffer2(relu_bin, relu_bin + strlen(relu_bin));
  const auto kernel_handle1 = std::make_shared<OpKernelBin>(op_desc1->GetName(), std::move(buffer2));
  op_desc1->SetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, kernel_handle1);

  OpDescPtr op_desc2 = std::make_shared<ge::OpDesc>("add", ADD);
  op_desc2->SetStreamId(0);
  op_desc2->SetId(2);
  const char add_bin[] = "cust_aicpu_add_kernel_bin_002";
  vector<char> add_buffer(add_bin, add_bin + strlen(add_bin));
  const auto kernel_handle2 = std::make_shared<OpKernelBin>(op_desc2->GetName(), std::move(add_buffer));
  op_desc2->SetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, kernel_handle2);

  std::string cust_aicpu_key0 = cust_aicpu_kernel_handle->GenerateKey(cust_aicpu_task_def0, op_desc0, 0);
  std::string cust_aicpu_key1 = cust_aicpu_kernel_handle->GenerateKey(cust_aicpu_task_def1, op_desc1, 0);
  EXPECT_EQ(cust_aicpu_key0, cust_aicpu_key1);
  std::string cust_aicpu_key2 = cust_aicpu_kernel_handle->GenerateKey(cust_aicpu_task_def2, op_desc2, 0);
  EXPECT_NE(cust_aicpu_key1, cust_aicpu_key2);

  EXPECT_EQ(cust_aicpu_kernel_handle->RegisterKernel(cust_aicpu_task_def0, op_desc0, cust_aicpu_key0), SUCCESS);
  EXPECT_EQ(cust_aicpu_kernel_handle->RegisterKernel(cust_aicpu_task_def1, op_desc1, cust_aicpu_key1), SUCCESS);
  EXPECT_EQ(cust_aicpu_kernel_handle->RegisterKernel(cust_aicpu_task_def2, op_desc2, cust_aicpu_key2), SUCCESS);
  EXPECT_EQ(cust_aicpu_kernel_handle->local_refer_cnt_.size(), 2);
  EXPECT_EQ(cust_aicpu_kernel_handle->local_refer_cnt_[cust_aicpu_key0], 2);
  EXPECT_EQ(cust_aicpu_kernel_handle->local_refer_cnt_[cust_aicpu_key2], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 2);
  EXPECT_EQ(KernelHandle::global_bin_store_[cust_aicpu_key0].refer_cnt, 2);
  EXPECT_EQ(KernelHandle::global_bin_store_[cust_aicpu_key2].refer_cnt, 1);

  auto cust_aicpu_bin_handle0 = cust_aicpu_kernel_handle->FindKernel(cust_aicpu_key0);
  EXPECT_NE(cust_aicpu_bin_handle0, nullptr);
  auto cust_aicpu_func_handle0 = KernelHandleUtils::GetFuncHandle(cust_aicpu_bin_handle0, "Relu", "RunCpuKernels");
  EXPECT_NE(cust_aicpu_func_handle0, nullptr);
  auto cust_aicpu_bin_handle1 = cust_aicpu_kernel_handle->FindKernel(cust_aicpu_key1);
  EXPECT_NE(cust_aicpu_bin_handle1, nullptr);
  auto cust_aicpu_bin_handle2 = cust_aicpu_kernel_handle->FindKernel(cust_aicpu_key2);
  EXPECT_NE(cust_aicpu_bin_handle2, nullptr);
  auto cust_aicpu_func_handle2 = KernelHandleUtils::GetFuncHandle(cust_aicpu_bin_handle2, "Add", "RunCpuKernels");
  EXPECT_NE(cust_aicpu_func_handle2, nullptr);

  EXPECT_EQ(kernel_manager.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 0);
}

TEST_F(UtestKernelManager, test_tiling_device_kernel_register_and_get_func) {
  KernelManager kernel_manager;
  auto tiling_device_kernel_handle = kernel_manager.GetKernelHandle(KernelHandleType::kTilingDevice);
  EXPECT_NE(tiling_device_kernel_handle, nullptr);
  auto &mm = ModelManager::GetInstance();
  std::string uniq_so_name = "1_vendors_test_libcust_opmaster.so";
  std::string so_name = "/opp/vendors/test/op_impl/ai_core/tbe/op_master_device/lib/libcust_opmaster.so";
  std::unique_ptr<char[]> so_bin = std::unique_ptr<char[]>(new (std::nothrow) char[so_name.length()]);
  (void)memcpy_s(so_bin.get(), so_name.length(), so_name.data(), so_name.length());
  OpSoBinPtr op_so_bin = std::make_shared<OpSoBin>(so_name, "", std::move(so_bin), so_name.length());
  mm.cust_op_master_so_names_to_unique_name_[uniq_so_name] = uniq_so_name;
  mm.cust_op_master_so_names_to_bin_[uniq_so_name] = op_so_bin;
  std::string unique_builtin_so_name = "libopmaster.so";
  std::string builtin_so_name = "/opp/built-in/op_master/libopmaster.so";
  std::unique_ptr<char[]> builtin_so_bin = std::unique_ptr<char[]>(new (std::nothrow) char[builtin_so_name.length()]);
  (void) memcpy_s(builtin_so_bin.get(), builtin_so_name.length(), builtin_so_name.data(), builtin_so_name.length());
  OpSoBinPtr builtin_op_so_bin = std::make_shared<OpSoBin>(builtin_so_name, "",
      std::move(builtin_so_bin), builtin_so_name.length());
  mm.built_in_op_master_so_names_to_bin_[unique_builtin_so_name] = builtin_op_so_bin;

  domi::TaskDef tiling_device_task_def0;
  tiling_device_task_def0.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL));
  tiling_device_task_def0.mutable_kernel()->set_so_name(so_name);
  tiling_device_task_def0.mutable_kernel()->set_kernel_name("RunCpuKernels");
  tiling_device_task_def0.mutable_kernel()->mutable_context()->set_kernel_type(
      static_cast<uint32_t>(ccKernelType::CUST_AI_CPU));

  domi::TaskDef tiling_device_task_def1;
  tiling_device_task_def1.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL));
  tiling_device_task_def1.mutable_kernel()->set_so_name(builtin_so_name);
  tiling_device_task_def1.mutable_kernel()->set_kernel_name("RunCpuKernels");
  tiling_device_task_def1.mutable_kernel()->mutable_context()->set_kernel_type(
      static_cast<uint32_t>(ccKernelType::AI_CPU));

  OpDescPtr op_desc0 = std::make_shared<ge::OpDesc>("relu", RELU);
  op_desc0->SetStreamId(0);
  op_desc0->SetId(0);
  OpDescPtr op_desc1 = std::make_shared<ge::OpDesc>("relu1", RELU);
  op_desc1->SetStreamId(0);
  op_desc1->SetId(1);

  std::string tiling_device_key0 = tiling_device_kernel_handle->GenerateKey(tiling_device_task_def0, op_desc0, 1);
  EXPECT_EQ(tiling_device_key0, "1_vendors_test_libcust_opmaster.so");
  std::string tiling_device_key1 = tiling_device_kernel_handle->GenerateKey(tiling_device_task_def1, op_desc1, 1);
  EXPECT_EQ(tiling_device_key1, "libopmaster.so");

  EXPECT_EQ(tiling_device_kernel_handle->RegisterKernel(tiling_device_task_def0, op_desc0, tiling_device_key0), SUCCESS);
  EXPECT_EQ(tiling_device_kernel_handle->RegisterKernel(tiling_device_task_def1, op_desc1, tiling_device_key1), SUCCESS);
  EXPECT_EQ(tiling_device_kernel_handle->local_refer_cnt_.size(), 2);
  EXPECT_EQ(tiling_device_kernel_handle->local_refer_cnt_[tiling_device_key0], 1);
  EXPECT_EQ(tiling_device_kernel_handle->local_refer_cnt_[tiling_device_key1], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 2);
  EXPECT_EQ(KernelHandle::global_bin_store_[tiling_device_key0].refer_cnt, 1);
  EXPECT_EQ(KernelHandle::global_bin_store_[tiling_device_key1].refer_cnt, 1);

  auto tiling_device_bin_handle0 = tiling_device_kernel_handle->FindKernel(tiling_device_key0);
  EXPECT_NE(tiling_device_bin_handle0, nullptr);
  auto tiling_device_func_handle0 = KernelHandleUtils::GetFuncHandle(tiling_device_bin_handle0, "Relu", "RunCpuKernels");
  EXPECT_NE(tiling_device_func_handle0, nullptr);
  auto tiling_device_bin_handle1 = tiling_device_kernel_handle->FindKernel(tiling_device_key1);
  EXPECT_NE(tiling_device_bin_handle1, nullptr);
  auto tiling_device_func_handle1 = KernelHandleUtils::GetFuncHandle(tiling_device_bin_handle1, "Relu", "RunCpuKernels");
  EXPECT_NE(tiling_device_func_handle1, nullptr);

  EXPECT_EQ(kernel_manager.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 0);
}

TEST_F(UtestKernelManager, test_kfc_kernel_register_and_get_func) {
  KernelManager kernel_manager;
  auto aicpu_kernel_handle = kernel_manager.GetKernelHandle(KernelHandleType::kAicpu);
  EXPECT_NE(aicpu_kernel_handle, nullptr);
  domi::TaskDef aicpu_task_def;
  aicpu_task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  aicpu_task_def.mutable_kernel()->set_so_name("libccl_kernels.so");
  aicpu_task_def.mutable_kernel()->set_kernel_name("RunAicpuKfcSrvLaunch");
  aicpu_task_def.mutable_kernel()->mutable_context()->set_kernel_type(
      static_cast<uint32_t>(ccKernelType::AI_CPU_KFC));

  OpDescPtr op_desc0 = std::make_shared<ge::OpDesc>("relu", RELU);
  op_desc0->SetStreamId(0);
  op_desc0->SetId(0);

  std::string aicpu_key0 = aicpu_kernel_handle->GenerateKey(aicpu_task_def, op_desc0, 0);
  EXPECT_EQ(aicpu_key0, "ReLU_libccl_kernels.so_AicpuKernel");

  EXPECT_EQ(aicpu_kernel_handle->RegisterKernel(aicpu_task_def, op_desc0, aicpu_key0), SUCCESS);
  EXPECT_EQ(aicpu_kernel_handle->local_refer_cnt_.size(), 1);
  EXPECT_EQ(aicpu_kernel_handle->local_refer_cnt_[aicpu_key0], 1);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 1);

  auto aicpu_bin_handle0 = aicpu_kernel_handle->FindKernel(aicpu_key0);
  EXPECT_NE(aicpu_bin_handle0, nullptr);
  auto aicpu_func_handle0 = KernelHandleUtils::GetFuncHandle(aicpu_bin_handle0, "Relu");
  EXPECT_NE(aicpu_func_handle0, nullptr);

  EXPECT_EQ(kernel_manager.ClearAllHandle(), SUCCESS);
  EXPECT_EQ(KernelHandle::global_bin_store_.size(), 0);
}  
}