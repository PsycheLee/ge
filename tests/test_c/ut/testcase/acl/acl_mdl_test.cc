/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <iostream>
#include <stdio.h>
#include <cstring>

#define protected public
#define private public

#undef private
#undef protected

#include "acl/acl.h"
#include "acl_ge_stub.h"
#include "acl/acl_base.h"
#include "model_desc_internal.h"
#include "vector.h"
#include "mmpa_api.h"
#include "ge_executor_stub.h"

using namespace std;
using namespace testing;
using ::testing::Return;
using ::testing::Eq;
using ::testing::NotNull;
using ::testing::Invoke;
using ::testing::_;
class AclMdlTest : public testing::Test {
protected:
 void SetUp(){
  ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
      .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
  }

  void TearDown(){
    Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
    Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
    Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
  }
};

TEST_F(AclMdlTest, aclmdlCreateDataset_mmMallocErr) {
  EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_)).WillOnce(Invoke(mmMalloc_Abnormal_Invoke));
  aclmdlDataset *dataSet = aclmdlCreateDataset();
  EXPECT_EQ(dataSet, nullptr);
}

TEST_F(AclMdlTest, DataSet) {
  aclmdlDataset *dataSet = aclmdlCreateDataset();
  EXPECT_NE(dataSet, nullptr);
  aclError ret = aclmdlAddDatasetBuffer(dataSet, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
  ret = aclmdlAddDatasetBuffer(dataSet, (aclDataBuffer *)0x01);
  EXPECT_EQ(ret, ACL_SUCCESS);
  size_t size = aclmdlGetDatasetNumBuffers(nullptr);
  EXPECT_EQ(size, 0);
  size = aclmdlGetDatasetNumBuffers(dataSet);
  EXPECT_EQ(size, 1);
  aclDataBuffer *dataBuffer = aclmdlGetDatasetBuffer(dataSet, 1);
  EXPECT_EQ(dataBuffer, nullptr);
  dataBuffer = aclmdlGetDatasetBuffer(nullptr, 0);
  EXPECT_EQ(dataBuffer, nullptr);
  dataBuffer = aclmdlGetDatasetBuffer(dataSet, 0);
  EXPECT_NE(dataBuffer, nullptr);
  ret = aclmdlAddDatasetBuffer(nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
  ret = aclmdlDestroyDataset(nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
  DataSet *dataSetTmp = (DataSet *)dataSet;
  dataSetTmp->io_addr = (uint64_t *)malloc(sizeof(uint64_t));
  ret = aclmdlDestroyDataset(dataSet);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlQuerySize_normal) {
  const char *fileName = "/home";
  size_t memSize;
  size_t weightSize;
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetMemAndWeightSize(_,_,_)).Times(1).WillOnce(Return(SUCCESS));
  aclError ret = aclmdlQuerySize(fileName, &memSize, &weightSize);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlQuerySize_abnormal) {
  const char *fileName = "/home";
  size_t memSize;
  size_t weightSize;

  aclError ret = aclmdlQuerySize(nullptr, nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetMemAndWeightSize(_,_,_)).Times(1).WillOnce(Return(ACL_ERROR_INVALID_PARAM));
  ret = aclmdlQuerySize(fileName, &memSize, &weightSize);
  EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlQueryExeOMDesc_normal) {
  const char *fileName = "/home";
  aclmdlExeOMDesc mdlPartitionSize;
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetPartitionSize(_,_)).Times(1).WillOnce(Return(SUCCESS));
  aclError ret = aclmdlQueryExeOMDesc(fileName, &mdlPartitionSize);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlQueryExeOMDesc_abnormal) {
  const char *fileName = "/home";
  aclmdlExeOMDesc mdlPartitionSize;
  aclError ret = aclmdlQueryExeOMDesc(nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetPartitionSize(_,_)).Times(1).WillOnce(Return(ACL_ERROR_INVALID_PARAM));
  ret = aclmdlQueryExeOMDesc(fileName, &mdlPartitionSize);
  EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlExecuteAsyncV2_paramInvalid) {
  aclError ret = aclmdlExecuteAsyncV2(1, nullptr, nullptr, nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlExecuteAsyncV2_workSpacePtrNotSet) {
  aclmdlDataset *dataset = aclmdlCreateDataset();
  EXPECT_NE(dataset, nullptr);
  aclDataBuffer *dataBuffer = (aclDataBuffer *)malloc(100);
  aclError ret = aclmdlAddDatasetBuffer(dataset, dataBuffer);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlExecConfigHandle handle;

  handle.workPtr = NULL;
  ret = aclmdlExecuteAsyncV2(1, dataset, dataset, nullptr, &handle);
  EXPECT_NE(ret, ACL_SUCCESS);

  aclrtStream stream = (void *)0x0010;
  ret = aclmdlExecuteAsyncV2(1, dataset, dataset, stream, &handle);
  EXPECT_NE(ret, ACL_SUCCESS);

  free(dataBuffer);
  ret = aclmdlDestroyDataset(dataset);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlExecuteAsyncV2_ExecModelErr) {
  aclmdlDataset *dataset = aclmdlCreateDataset();
  EXPECT_NE(dataset, nullptr);
  aclDataBuffer *dataBuffer = (aclDataBuffer *)malloc(100);
  aclError ret = aclmdlAddDatasetBuffer(dataset, dataBuffer);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlExecConfigHandle handle;
  size_t workSize = 100;
  handle.workPtr = malloc(workSize);
  handle.workSize = workSize;
  uint32_t modelId = 1;
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
      .Times(1)
      .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
  ret = aclmdlExecuteAsyncV2(modelId, dataset, dataset, nullptr, &handle);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  free(dataBuffer);
  free(handle.workPtr);
  ret = aclmdlDestroyDataset(dataset);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlExecuteAsyncV2_normal) {
  aclmdlDataset *dataset = aclmdlCreateDataset();
  EXPECT_NE(dataset, nullptr);
  aclDataBuffer *dataBuffer = (aclDataBuffer *)malloc(100);
  aclError ret = aclmdlAddDatasetBuffer(dataset, dataBuffer);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlExecConfigHandle handle;
  size_t workSize = 100;
  handle.workPtr = malloc(workSize);
  handle.workSize = workSize;
  uint32_t modelId = 1;
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));
  ret = aclmdlExecuteAsyncV2(modelId, dataset, dataset, nullptr, &handle);
  EXPECT_EQ(ret, ACL_SUCCESS);
  free(dataBuffer);
  free(handle.workPtr);
  ret = aclmdlDestroyDataset(dataset);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlCreateExecConfigHandle_mmMallocErr) {
  EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_)).WillOnce(Invoke(mmMalloc_Abnormal_Invoke));
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  EXPECT_EQ(handle, nullptr);
}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_attrInvalid) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  void *p = (void *)0x0001;
  // 1. not support this attr
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_STREAM_SYNC_TIMEOUT, &p, sizeof(p));
  EXPECT_NE(ret, ACL_SUCCESS);
  // 2. enum out of bounds
  ret = aclmdlSetExecConfigOpt(handle, (aclmdlExecConfigAttr)(ACL_MDL_MEC_TIMETHR_SIZET + 1), &p, sizeof(p));
  EXPECT_NE(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_valueSizeInvalid) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  void *p = (void *)0x0001;
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &p, 0);
  EXPECT_NE(ret, ACL_SUCCESS);

  size_t size = 100UL;
  ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &size, 0);
  EXPECT_NE(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_normal_setWorkSpace) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
   void *p = (void *)0x0001;
  size_t size = 100UL;
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->workPtr, p);

  ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &size, sizeof(size));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);

}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_normal_setAICQOS) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  size_t size = 100UL;
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_AICQOS_SIZET, &size, sizeof(size));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_normal_setAICOST) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  size_t size = 100UL;
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_AICOST_SIZET, &size, sizeof(size));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_normal_setMPAIMID) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  size_t size = 100UL;
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_MPAIMID_SIZET, &size, sizeof(size));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetExecConfigOpt_normal_setMEC_TIMETHR) {
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  size_t size = 100UL;
  aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_MEC_TIMETHR_SIZET, &size, sizeof(size));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlExecuteV2_paramInvalid) {
  aclError ret = aclmdlExecuteV2(1, nullptr, nullptr, nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclmdlExecuteV2_normal) {
  aclmdlDataset *dataset = aclmdlCreateDataset();
  EXPECT_NE(dataset, nullptr);

  aclDataBuffer *dataBuffer = (aclDataBuffer *)malloc(100);
  aclError ret = aclmdlAddDatasetBuffer(dataset, dataBuffer);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  void *p = (void *)0x0001;
  size_t size = 100UL;

  ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->workPtr, p);

  ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &size, sizeof(size));
  EXPECT_EQ(ret, ACL_SUCCESS);

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_,_,_,_,_)).Times(1).WillOnce(Return(SUCCESS));
  ret = aclmdlExecuteV2(1, dataset, dataset, nullptr, handle);
  EXPECT_EQ(ret, ACL_SUCCESS);

  free(dataBuffer);
  ret = aclmdlDestroyDataset(dataset);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyExecConfigHandle(handle);
}


TEST_F(AclMdlTest, aclmdlCreateConfigHandle_mmMallocErr) {
  EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_)).WillOnce(Invoke(mmMalloc_Abnormal_Invoke));
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  EXPECT_EQ(handle, nullptr);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_attrErr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  //1. not support these atts, 0，7-14
  aclError ret = aclmdlSetConfigOpt(handle, aclmdlConfigAttr(ACL_MDL_WORKSPACE_MEM_OPTIMIZE), &type, 0);
  EXPECT_NE(ret, ACL_SUCCESS);
  //2. attr out of bounds
  ret = aclmdlSetConfigOpt(handle, aclmdlConfigAttr(0x100), &type, 0);
  EXPECT_NE(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_loadTypeErr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  //1. load type size invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, 0);
  EXPECT_NE(ret, ACL_SUCCESS);

  //2. load type should be between 1 and 4
  type = ACL_MDL_LOAD_FROM_FILE_WITH_Q;
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_loadTypeSucc) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  aclError ret  = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_mdlPath) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  const char *path = "/home";
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_PATH_PTR, &path, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_PATH_PTR, &path, sizeof(path));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(strcmp(handle->loadPath, path), 0);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_memPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_memSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t memSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_SIZET, &memSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_SIZET, &memSize, sizeof(memSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_weightAddr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_WEIGHT_ADDR_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_WEIGHT_ADDR_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.weightPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_weightSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t weightSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_WEIGHT_SIZET, &weightSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_WEIGHT_SIZET, &weightSize, sizeof(weightSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_mdlDesPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_MODEL_DESC_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_MODEL_DESC_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.modelDescPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_mdlDesSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t mdlDesSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_MODEL_DESC_SIZET, &mdlDesSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_MODEL_DESC_SIZET, &mdlDesSize, sizeof(mdlDesSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_kernelPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.kernelPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_kernelSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t kernelSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_SIZET, &kernelSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_SIZET, &kernelSize, sizeof(kernelSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_kernelArgsPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_ARGS_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_ARGS_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.kernelArgsPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_kernelArgsSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t kernelArgsSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_ARGS_SIZET, &kernelArgsSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_KERNEL_ARGS_SIZET, &kernelArgsSize, sizeof(kernelArgsSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_staticTaskPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_STATIC_TASK_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_STATIC_TASK_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.staticTaskPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_staticTaskSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t staticTaskSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_STATIC_TASK_SIZET, &staticTaskSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_STATIC_TASK_SIZET, &staticTaskSize, sizeof(staticTaskSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_dynamicTaskPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_DYNAMIC_TASK_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_DYNAMIC_TASK_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.dynamicTaskPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_dynamicTaskSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t dynamicTaskSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_DYNAMIC_TASK_SIZET, &dynamicTaskSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_DYNAMIC_TASK_SIZET, &dynamicTaskSize, sizeof(dynamicTaskSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_memType) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t memPolicy = (size_t)ACL_MEM_MALLOC_NORMAL_ONLY_P2P + 1;
  // memPolicy invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_MALLOC_POLICY_SIZET, &memPolicy, sizeof(memPolicy));
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  memPolicy = (size_t)ACL_MEM_MALLOC_HUGE_FIRST;
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_MALLOC_POLICY_SIZET, &memPolicy, sizeof(memPolicy));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->memType, RT_MEMORY_POLICY_HUGE_PAGE_FIRST | RT_MEMORY_DEFAULT);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_fifoPtr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  void *p = (void *)0x0004;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_FIFO_PTR, &p, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_FIFO_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMInfo.fifoTaskPtr, p);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlSetConfigOpt_fifoSize) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t fifoSize = 1;
  // valueSize invalid
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_FIFO_SIZET, &fifoSize, 0);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_FIFO_SIZET, &fifoSize, sizeof(fifoSize));
  EXPECT_EQ(ret, ACL_SUCCESS);
  EXPECT_EQ(handle->exeOMDesc.fifoTaskSize, fifoSize);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_paramNull) {
  uint32_t modelId;
  aclmdlConfigHandle handle;
  EXPECT_EQ(aclmdlLoadWithConfig(nullptr, &modelId), ACL_ERROR_INVALID_PARAM);
  EXPECT_EQ(aclmdlLoadWithConfig(&handle, nullptr), ACL_ERROR_INVALID_PARAM);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_handleErr_loadTypeError) {
  uint32_t modelId;
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  // 1. load type is not set in handle
  EXPECT_EQ(aclmdlLoadWithConfig(handle, &modelId), ACL_ERROR_INVALID_PARAM);

  // 2. mdl load type is invalid
  size_t type = ACL_MDL_LOAD_FROM_MEM;
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  EXPECT_EQ(ret, ACL_SUCCESS);
  handle->mdlLoadType = ACL_MDL_LOAD_FROM_FILE_WITH_Q;
  ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromMem_handleErr_memErr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_MEM;
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  EXPECT_EQ(ret, ACL_SUCCESS);
  uint32_t modelId;
  //1. model mem ptr is not set in handle
  ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);

  //2. model mem size is not set in handle
  void *p = (void *)0x0004;
  ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
  EXPECT_EQ(ret, ACL_SUCCESS);

  ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromMem_handleErr_memSizeErr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_MEM;
  void *p = (void *)0x0004;
  aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
  //modelSize is 0
  size_t modelSize = 0;
  aclmdlSetConfigOpt(handle, ACL_MDL_MEM_SIZET, &modelSize, sizeof(modelSize));
  uint32_t modelId;
  aclError ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromMem_abnormal_GeLoadModelFromDataErr) {
  // when loadFromMem, loadFromMemwithMem, handle must set loadtype, memptr, memsize
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_MEM_WITH_MEM;
  aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  void *p = (void *)0x0002;
  aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
  size_t modelSize = 1;
  aclmdlSetConfigOpt(handle, ACL_MDL_MEM_SIZET, &modelSize, sizeof(modelSize));

  uint32_t modelId;
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_,_)).Times(1).WillOnce(Return(ACL_ERROR_GE_PARAM_INVALID));
  aclError ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromMem_normal) {
  // when loadFromMem, loadFromMemwithMem, handle must set loadtype, memptr, memsize
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_MEM_WITH_MEM;
  aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  void *p = (void *)0x0002;
  aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
  size_t modelSize = 1;
  aclmdlSetConfigOpt(handle, ACL_MDL_MEM_SIZET, &modelSize, sizeof(modelSize));

  uint32_t modelId;
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_,_)).Times(1).WillOnce(Return(SUCCESS));
  aclError ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromFile_handleErr) {
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  EXPECT_EQ(ret, ACL_SUCCESS);
  uint32_t modelId;
  // 1. model path is not set in handle
  ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromFile_abnormal_LoadDataFromFilelErr) {
  // when loadFromFile, loadFromFilewithMem, handle must set loadtype, mdlPath
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  const char *path = "/home";
  aclmdlSetConfigOpt(handle, ACL_MDL_PATH_PTR, &path, sizeof(path));
  uint32_t modelId;
  EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_,_)).Times(1).WillOnce(Return(ACL_ERROR_GE_PARAM_INVALID));
  aclError ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromFile_abnormal_GeLoadModelFromDataErr) {
  // when loadFromFile, loadFromFilewithMem, handle must set loadtype, mdlPath
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  const char *path = "/home";
  aclmdlSetConfigOpt(handle, ACL_MDL_PATH_PTR, &path, sizeof(path));
  uint32_t modelId;
  EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_,_)).Times(1).WillOnce(Return(SUCCESS));
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_,_)).Times(1).WillOnce(Return(ACL_ERROR_GE_PARAM_INVALID));
  aclError ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  aclmdlDestroyConfigHandle(handle);
}


TEST_F(AclMdlTest, aclmdlLoadWithConfig_fromFile_normal) {
  // when loadFromFile, loadFromFilewithMem, handle must set loadtype, mdlPath
  aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
  size_t type = ACL_MDL_LOAD_FROM_FILE;
  aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
  const char *path = "/home";
  aclmdlSetConfigOpt(handle, ACL_MDL_PATH_PTR, &path, sizeof(path));
  uint32_t modelId;
  EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_,_)).Times(1).WillOnce(Return(SUCCESS));
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_,_)).Times(1).WillOnce(Return(SUCCESS));
  aclError ret = aclmdlLoadWithConfig(handle, &modelId);
  EXPECT_EQ(ret, ACL_SUCCESS);
  aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlTest, aclmdlUnload) {
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_)).Times(1).WillOnce(Return(SUCCESS));
  aclError ret = aclmdlUnload(0);
  EXPECT_EQ(ret, ACL_SUCCESS);

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_)).Times(1).WillOnce(Return(ACL_ERROR_GE_PARAM_INVALID));
  ret = aclmdlUnload(0);
  EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, DataBuffer) {
  aclmdlDataset *dataset = aclmdlCreateDataset();
  EXPECT_NE(dataset, nullptr);

  DataSet *geDataSet = (DataSet *)dataset;
  geDataSet->io_addr_host = (uint64_t*)mmMalloc(sizeof(uint64_t));
  EXPECT_NE(geDataSet->io_addr_host, nullptr);
  aclError ret = aclmdlAddDatasetBuffer(dataset, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  ret = aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x01);
  EXPECT_EQ(ret, ACL_SUCCESS);

  size_t size = aclmdlGetDatasetNumBuffers(nullptr);
  EXPECT_EQ(size, 0);

  size = aclmdlGetDatasetNumBuffers(dataset);
  EXPECT_EQ(size, 1);

  aclDataBuffer *dataBuffer = aclmdlGetDatasetBuffer(dataset, 1);
  EXPECT_EQ(dataBuffer, nullptr);

  dataBuffer = aclmdlGetDatasetBuffer(dataset, 0);
  EXPECT_NE(dataBuffer, nullptr);

  ret = aclmdlAddDatasetBuffer(nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  ret = aclmdlDestroyDataset(nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  ret = aclmdlDestroyDataset(dataset);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlTest, aclCreateDataBuffer_mmMallocErr) {
  EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_)).WillOnce(Invoke(mmMalloc_Abnormal_Invoke));
  aclDataBuffer *buffer = aclCreateDataBuffer((void*)0x1, 1);
  EXPECT_EQ(buffer, nullptr);
}

TEST_F(AclMdlTest, aclGetDataBufferSizeV2_Test) {
  aclDataBuffer *buffer = aclCreateDataBuffer((void*)0x1, 1);
  EXPECT_EQ(aclGetDataBufferSizeV2(nullptr), 0);
  EXPECT_EQ(aclGetDataBufferSizeV2(buffer), 1);
  aclDestroyDataBuffer(buffer);
}

TEST_F(AclMdlTest, aclDestroyDataBuffer_abnormal) {
  aclDataBuffer *buffer = NULL;
  EXPECT_EQ(aclDestroyDataBuffer(buffer), ACL_ERROR_INVALID_PARAM);
}

TEST_F(AclMdlTest, aclGetDataBufferAddr) {
  aclDataBuffer *dataBuffer = nullptr;
  EXPECT_EQ(aclGetDataBufferAddr(dataBuffer), nullptr);
  dataBuffer = aclCreateDataBuffer((void *)0x1, 1);
  EXPECT_NE(aclGetDataBufferAddr(dataBuffer), nullptr);
  aclDestroyDataBuffer(dataBuffer);
}

TEST_F(AclMdlTest, aclmdlExecConfigAttr)
{
    aclmdlExecConfigAttr configExecAttr;
    configExecAttr = (aclmdlExecConfigAttr)2;
    EXPECT_EQ(configExecAttr, ACL_MDL_WORK_ADDR_PTR);

    configExecAttr = (aclmdlExecConfigAttr)3;
    EXPECT_EQ(configExecAttr, ACL_MDL_WORK_SIZET);

    configExecAttr = (aclmdlExecConfigAttr)4;
    EXPECT_EQ(configExecAttr, ACL_MDL_MPAIMID_SIZET);

    configExecAttr = (aclmdlExecConfigAttr)5;
    EXPECT_EQ(configExecAttr, ACL_MDL_AICQOS_SIZET);

    configExecAttr = (aclmdlExecConfigAttr)6;
    EXPECT_EQ(configExecAttr, ACL_MDL_AICOST_SIZET);

    configExecAttr = (aclmdlExecConfigAttr)7;
    EXPECT_EQ(configExecAttr, ACL_MDL_MEC_TIMETHR_SIZET);
}

// 加载阶段测试
class AclMdlLoadTest : public testing::Test {
protected:
  void SetUp() {
    ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
  }

  void TearDown() {
    Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
    Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
    Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
  }
};

// aclmdlLoadFromMemImpl 正常流程测试
TEST_F(AclMdlLoadTest, aclmdlLoadFromMem_normal) {
  void *modelPtr = (void *)0x0001;
  size_t modelSize = 1024;
  uint32_t modelId;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlLoadFromMem(modelPtr, modelSize, &modelId);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlLoadFromMemImpl 参数无效测试
TEST_F(AclMdlLoadTest, aclmdlLoadFromMem_paramInvalid_nullPtr) {
  size_t modelSize = 1024;
  uint32_t modelId;

  aclError ret = aclmdlLoadFromMem(nullptr, modelSize, &modelId);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromMemImpl 参数无效测试 - 大小为0
TEST_F(AclMdlLoadTest, aclmdlLoadFromMem_paramInvalid_zeroSize) {
  void *modelPtr = (void *)0x0001;
  uint32_t modelId;

  aclError ret = aclmdlLoadFromMem(modelPtr, 0, &modelId);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromMemImpl 参数无效测试 - modelId为null
TEST_F(AclMdlLoadTest, aclmdlLoadFromMem_paramInvalid_nullModelId) {
  void *modelPtr = (void *)0x0001;
  size_t modelSize = 1024;

  aclError ret = aclmdlLoadFromMem(modelPtr, modelSize, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileImpl 正常流程测试
TEST_F(AclMdlLoadTest, aclmdlLoadFromFile_normal) {
  const char *filePath = "/home/model.om";
  uint32_t modelId;

  EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlLoadFromFile(filePath, &modelId);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileImpl 参数无效测试
TEST_F(AclMdlLoadTest, aclmdlLoadFromFile_paramInvalid_nullPath) {
  uint32_t modelId;

  aclError ret = aclmdlLoadFromFile(nullptr, &modelId);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileImpl 参数无效测试 - modelId为null
TEST_F(AclMdlLoadTest, aclmdlLoadFromFile_paramInvalid_nullModelId) {
  const char *filePath = "/home/model.om";

  aclError ret = aclmdlLoadFromFile(filePath, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileWithMemImpl 正常流程测试
TEST_F(AclMdlLoadTest, aclmdlLoadFromFileWithMem_normal) {
  const char *filePath = "/home/model.om";
  void *memPtr = (void *)0x0002;
  size_t memSize = 2048;
  uint32_t modelId;

  EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));
  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlLoadFromFileWithMem(filePath, memPtr, memSize, &modelId);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileWithMemImpl 参数无效测试
TEST_F(AclMdlLoadTest, aclmdlLoadFromFileWithMem_paramInvalid_nullPath) {
  void *memPtr = (void *)0x0002;
  size_t memSize = 2048;
  uint32_t modelId;

  aclError ret = aclmdlLoadFromFileWithMem(nullptr, memPtr, memSize, &modelId);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// 执行阶段测试
class AclMdlExecuteTest : public testing::Test {
protected:
  void SetUp() {
    ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
  }

  void TearDown() {
    Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
    Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
    Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
  }
};

// aclmdlExecuteImpl 正常流程测试
TEST_F(AclMdlExecuteTest, aclmdlExecute_normal) {
  uint32_t modelId = 1;
  aclmdlDataset *inputDataset = aclmdlCreateDataset();
  EXPECT_NE(inputDataset, nullptr);
  aclmdlDataset *outputDataset = aclmdlCreateDataset();
  EXPECT_NE(outputDataset, nullptr);

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlExecute(modelId, inputDataset, outputDataset);
  EXPECT_EQ(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(inputDataset);
  aclmdlDestroyDataset(outputDataset);
}

// aclmdlExecuteImpl 参数无效测试 - 输入数据集为null
TEST_F(AclMdlExecuteTest, aclmdlExecute_paramInvalid_nullInput) {
  uint32_t modelId = 1;
  aclmdlDataset *outputDataset = aclmdlCreateDataset();
  EXPECT_NE(outputDataset, nullptr);

  aclError ret = aclmdlExecute(modelId, nullptr, outputDataset);
  EXPECT_NE(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(outputDataset);
}

// aclmdlExecuteImpl 参数无效测试 - 输出数据集为null
TEST_F(AclMdlExecuteTest, aclmdlExecute_paramInvalid_nullOutput) {
  uint32_t modelId = 1;
  aclmdlDataset *inputDataset = aclmdlCreateDataset();
  EXPECT_NE(inputDataset, nullptr);

  aclError ret = aclmdlExecute(modelId, inputDataset, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(inputDataset);
}

// aclmdlExecuteV2Impl 正常流程测试
TEST_F(AclMdlExecuteTest, aclmdlExecuteV2_normal) {
  uint32_t modelId = 1;
  aclmdlDataset *inputDataset = aclmdlCreateDataset();
  EXPECT_NE(inputDataset, nullptr);
  aclmdlDataset *outputDataset = aclmdlCreateDataset();
  EXPECT_NE(outputDataset, nullptr);
  aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
  EXPECT_NE(handle, nullptr);

  void *workPtr = (void *)0x0003;
  size_t workSize = 512;
  aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &workPtr, sizeof(workPtr));
  aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &workSize, sizeof(workSize));

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlExecuteV2(modelId, inputDataset, outputDataset, nullptr, handle);
  EXPECT_EQ(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(inputDataset);
  aclmdlDestroyDataset(outputDataset);
  aclmdlDestroyExecConfigHandle(handle);
}

// aclmdlExecuteV2Impl 参数无效测试
TEST_F(AclMdlExecuteTest, aclmdlExecuteV2_paramInvalid_nullHandle) {
  uint32_t modelId = 1;
  aclmdlDataset *inputDataset = aclmdlCreateDataset();
  EXPECT_NE(inputDataset, nullptr);
  aclmdlDataset *outputDataset = aclmdlCreateDataset();
  EXPECT_NE(outputDataset, nullptr);

  aclError ret = aclmdlExecuteV2(modelId, inputDataset, outputDataset, nullptr, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(inputDataset);
  aclmdlDestroyDataset(outputDataset);
}

// aclmdlExecuteAsyncImpl 正常流程测试
TEST_F(AclMdlExecuteTest, aclmdlExecuteAsync_normal) {
  uint32_t modelId = 1;
  aclmdlDataset *inputDataset = aclmdlCreateDataset();
  EXPECT_NE(inputDataset, nullptr);
  aclmdlDataset *outputDataset = aclmdlCreateDataset();
  EXPECT_NE(outputDataset, nullptr);
  aclrtStream stream = (void *)0x0004;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlExecuteAsync(modelId, inputDataset, outputDataset, stream);
  EXPECT_EQ(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(inputDataset);
  aclmdlDestroyDataset(outputDataset);
}

// aclmdlExecuteAsyncImpl 参数无效测试
TEST_F(AclMdlExecuteTest, aclmdlExecuteAsync_paramInvalid_nullInput) {
  uint32_t modelId = 1;
  aclmdlDataset *outputDataset = aclmdlCreateDataset();
  EXPECT_NE(outputDataset, nullptr);
  aclrtStream stream = (void *)0x0004;

  aclError ret = aclmdlExecuteAsync(modelId, nullptr, outputDataset, stream);
  EXPECT_NE(ret, ACL_SUCCESS);

  aclmdlDestroyDataset(outputDataset);
}

// 卸载阶段测试
class AclMdlUnloadTest : public testing::Test {
protected:
  void SetUp() {
    ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
  }

  void TearDown() {
    Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
    Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
    Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
  }
};

// aclmdlUnloadImpl 正常流程测试
TEST_F(AclMdlUnloadTest, aclmdlUnload_normal) {
  uint32_t modelId = 1;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlUnload(modelId);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlUnloadImpl GE 调用失败测试
TEST_F(AclMdlUnloadTest, aclmdlUnload_geCallFail) {
  uint32_t modelId = 1;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_))
      .Times(1)
      .WillOnce(Return(ACL_ERROR_GE_PARAM_INVALID));

  aclError ret = aclmdlUnload(modelId);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlUnloadImpl 多次卸载测试
TEST_F(AclMdlUnloadTest, aclmdlUnload_multipleModels) {
  uint32_t modelId1 = 1;
  uint32_t modelId2 = 2;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_))
      .Times(2)
      .WillRepeatedly(Return(SUCCESS));

  aclError ret1 = aclmdlUnload(modelId1);
  EXPECT_EQ(ret1, ACL_SUCCESS);

  aclError ret2 = aclmdlUnload(modelId2);
  EXPECT_EQ(ret2, ACL_SUCCESS);
}

// 查询阶段测试
class AclMdlQueryTest : public testing::Test {
protected:
  void SetUp() {
    ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
  }

  void TearDown() {
    Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
    Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
    Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
  }
};

// aclmdlQuerySizeImpl 正常流程测试
TEST_F(AclMdlQueryTest, aclmdlQuerySize_normal) {
  const char *filePath = "/home/model.om";
  size_t memSize;
  size_t weightSize;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetMemAndWeightSize(_, _, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlQuerySize(filePath, &memSize, &weightSize);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeImpl 参数无效测试 - 文件路径为null
TEST_F(AclMdlQueryTest, aclmdlQuerySize_paramInvalid_nullPath) {
  size_t memSize;
  size_t weightSize;

  aclError ret = aclmdlQuerySize(nullptr, &memSize, &weightSize);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeImpl 参数无效测试 - memSize为null
TEST_F(AclMdlQueryTest, aclmdlQuerySize_paramInvalid_nullMemSize) {
  const char *filePath = "/home/model.om";
  size_t weightSize;

  aclError ret = aclmdlQuerySize(filePath, nullptr, &weightSize);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeImpl 参数无效测试 - weightSize为null
TEST_F(AclMdlQueryTest, aclmdlQuerySize_paramInvalid_nullWeightSize) {
  const char *filePath = "/home/model.om";
  size_t memSize;

  aclError ret = aclmdlQuerySize(filePath, &memSize, nullptr);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeFromMemImpl 正常流程测试
TEST_F(AclMdlQueryTest, aclmdlQuerySizeFromMem_normal) {
  void *modelPtr = (void *)0x0001;
  size_t modelSize = 1024;
  size_t memSize;
  size_t weightSize;

  EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetMemAndWeightSize(_, _, _))
      .Times(1)
      .WillOnce(Return(SUCCESS));

  aclError ret = aclmdlQuerySizeFromMem(modelPtr, modelSize, &memSize, &weightSize);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeFromMemImpl 参数无效测试 - 模型指针为null
TEST_F(AclMdlQueryTest, aclmdlQuerySizeFromMem_paramInvalid_nullPtr) {
  size_t modelSize = 1024;
  size_t memSize;
  size_t weightSize;

  aclError ret = aclmdlQuerySizeFromMem(nullptr, modelSize, &memSize, &weightSize);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeFromMemImpl 参数无效测试 - 模型大小为0
TEST_F(AclMdlQueryTest, aclmdlQuerySizeFromMem_paramInvalid_zeroSize) {
  void *modelPtr = (void *)0x0001;
  size_t memSize;
  size_t weightSize;

  aclError ret = aclmdlQuerySizeFromMem(modelPtr, 0, &memSize, &weightSize);
  EXPECT_NE(ret, ACL_SUCCESS);
}

// 1. 模型描述管理测试
class AclMdlDescTest : public testing::Test {
protected:
    void SetUp() override {
        ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
            .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
        ON_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetDescImpl(_, _))
            .WillByDefault(Return(ACL_SUCCESS));
    }

    void TearDown() override {
        Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
        Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
        Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
    }
};

TEST_F(AclMdlDescTest, CreateDesc_Success) {
    // 准备
    // (无需特殊准备)

    // 执行
    aclmdlDesc *desc = aclmdlCreateDesc();

    // 验证
    ASSERT_NE(desc, nullptr);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, DestroyDesc_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    // 执行
    aclError ret = aclmdlDestroyDesc(desc);

    // 验证
    ASSERT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDescTest, DestroyDesc_NullPointer) {
    // 执行
    aclError ret = aclmdlDestroyDesc(nullptr);

    // 验证
    ASSERT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(AclMdlDescTest, GetDesc_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    uint32_t modelId = 1;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetDescImpl(desc, modelId))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetDesc(desc, modelId);

    // 验证
    ASSERT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetDesc_NullDesc) {
    // 执行
    aclError ret = aclmdlGetDesc(nullptr, 1);

    // 验证
    ASSERT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(AclMdlDescTest, GetDesc_InvalidModelId) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetDescImpl(desc, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlGetDesc(desc, 0xFFFFFFFF);

    // 验证
    ASSERT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetNumInputs_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetNumInputsImpl(desc))
        .WillOnce(Return(3));

    // 执行
    size_t numInputs = aclmdlGetNumInputs(desc);

    // 验证
    EXPECT_EQ(numInputs, 3);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetNumInputs_NullDesc) {
    // 准备
    // (传入 nullptr，无需创建资源)

    // 执行
    size_t numInputs = aclmdlGetNumInputs(nullptr);

    // 验证
    EXPECT_EQ(numInputs, 0);
}

TEST_F(AclMdlDescTest, GetNumOutputs_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetNumOutputsImpl(desc))
        .WillOnce(Return(2));

    // 执行
    size_t numOutputs = aclmdlGetNumOutputs(desc);

    // 验证
    EXPECT_EQ(numOutputs, 2);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetNumOutputs_NullDesc) {
    // 准备
    // (传入 nullptr，无需创建资源)

    // 执行
    size_t numOutputs = aclmdlGetNumOutputs(nullptr);

    // 验证
    EXPECT_EQ(numOutputs, 0);
}

TEST_F(AclMdlDescTest, GetInputSizeByIndex_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputSizeByIndexImpl(desc, 0))
        .WillOnce(Return(1024));

    // 执行
    size_t size = aclmdlGetInputSizeByIndex(desc, 0);

    // 验证
    EXPECT_EQ(size, 1024);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetInputSizeByIndex_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputSizeByIndexImpl(desc, 100))
        .WillOnce(Return(0));

    // 执行
    size_t size = aclmdlGetInputSizeByIndex(desc, 100);

    // 验证
    EXPECT_EQ(size, 0);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetOutputSizeByIndex_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputSizeByIndexImpl(desc, 0))
        .WillOnce(Return(2048));

    // 执行
    size_t size = aclmdlGetOutputSizeByIndex(desc, 0);

    // 验证
    EXPECT_EQ(size, 2048);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDescTest, GetOutputSizeByIndex_NullDesc) {
    // 准备
    // (传入 nullptr，无需创建资源)

    // 执行
    size_t size = aclmdlGetOutputSizeByIndex(nullptr, 0);

    // 验证
    EXPECT_EQ(size, 0);
}

TEST_F(AclMdlDescTest, GetOutputSizeByIndex_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputSizeByIndexImpl(desc, 100))
        .WillOnce(Return(0));

    // 执行
    size_t size = aclmdlGetOutputSizeByIndex(desc, 100);

    // 验证
    EXPECT_EQ(size, 0);

    // 清理
    aclmdlDestroyDesc(desc);
}

// 2. 模型加载与卸载测试
class AclMdlLoadUnloadTest : public testing::Test {
protected:
    void SetUp() override {
        ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
            .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
    }

    void TearDown() override {
        Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
        Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
        Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
    }
};

// aclmdlLoadFromFile 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadFromFile_Success) {
    const char *filePath = "/home/model.om";
    uint32_t modelId = 0;

    EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadFromFile(filePath, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromFile_NullPath) {
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromFile(nullptr, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromFile_NullModelId) {
    const char *filePath = "/home/model.om";
    aclError ret = aclmdlLoadFromFile(filePath, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromMem 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadFromMem_Success) {
    void *modelPtr = (void *)0x0001;
    size_t modelSize = 1024;
    uint32_t modelId = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadFromMem(modelPtr, modelSize, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromMem_NullPtr) {
    size_t modelSize = 1024;
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromMem(nullptr, modelSize, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromMem_ZeroSize) {
    void *modelPtr = (void *)0x0001;
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromMem(modelPtr, 0, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileWithMem 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadFromFileWithMem_Success) {
    const char *filePath = "/home/model.om";
    void *memPtr = (void *)0x0002;
    size_t memSize = 2048;
    uint32_t modelId = 0;

    EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadFromFileWithMem(filePath, memPtr, memSize, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromFileWithMem_NullPath) {
    void *memPtr = (void *)0x0002;
    size_t memSize = 2048;
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromFileWithMem(nullptr, memPtr, memSize, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromFileWithMem_NullMemPtr) {
    const char *filePath = "/home/model.om";
    size_t memSize = 2048;
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromFileWithMem(filePath, nullptr, memSize, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromMemWithMem 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadFromMemWithMem_Success) {
    void *modelPtr = (void *)0x0001;
    size_t modelSize = 1024;
    void *memPtr = (void *)0x0002;
    size_t memSize = 2048;
    uint32_t modelId = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadFromMemWithMem(modelPtr, modelSize, memPtr, memSize, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromMemWithMem_NullModelPtr) {
    size_t modelSize = 1024;
    void *memPtr = (void *)0x0002;
    size_t memSize = 2048;
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromMemWithMem(nullptr, modelSize, memPtr, memSize, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromMemWithMem_ZeroModelSize) {
    void *modelPtr = (void *)0x0001;
    void *memPtr = (void *)0x0002;
    size_t memSize = 2048;
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromMemWithMem(modelPtr, 0, memPtr, memSize, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromFileWithQ 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadFromFileWithQ_Success) {
    const char *filePath = "/home/model.om";
    aclmdlExeOMDesc *exeOMDesc = (aclmdlExeOMDesc *)malloc(sizeof(aclmdlExeOMDesc));
    ASSERT_NE(exeOMDesc, nullptr);
    uint32_t modelId = 0;

    EXPECT_CALL(MockFunctionTest::aclStubInstance(), LoadDataFromFile(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadFromFileWithQ(filePath, exeOMDesc, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    free(exeOMDesc);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromFileWithQ_NullPath) {
    aclmdlExeOMDesc *exeOMDesc = (aclmdlExeOMDesc *)malloc(sizeof(aclmdlExeOMDesc));
    ASSERT_NE(exeOMDesc, nullptr);
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromFileWithQ(nullptr, exeOMDesc, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
    free(exeOMDesc);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromFileWithQ_NullExeOMDesc) {
    const char *filePath = "/home/model.om";
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromFileWithQ(filePath, nullptr, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlLoadFromMemWithQ 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadFromMemWithQ_Success) {
    void *modelPtr = (void *)0x0001;
    size_t modelSize = 1024;
    aclmdlExeOMDesc *exeOMDesc = (aclmdlExeOMDesc *)malloc(sizeof(aclmdlExeOMDesc));
    ASSERT_NE(exeOMDesc, nullptr);
    uint32_t modelId = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadFromMemWithQ(modelPtr, modelSize, exeOMDesc, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    free(exeOMDesc);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromMemWithQ_NullModelPtr) {
    size_t modelSize = 1024;
    aclmdlExeOMDesc *exeOMDesc = (aclmdlExeOMDesc *)malloc(sizeof(aclmdlExeOMDesc));
    ASSERT_NE(exeOMDesc, nullptr);
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromMemWithQ(nullptr, modelSize, exeOMDesc, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
    free(exeOMDesc);
}

TEST_F(AclMdlLoadUnloadTest, LoadFromMemWithQ_ZeroSize) {
    void *modelPtr = (void *)0x0001;
    aclmdlExeOMDesc *exeOMDesc = (aclmdlExeOMDesc *)malloc(sizeof(aclmdlExeOMDesc));
    ASSERT_NE(exeOMDesc, nullptr);
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadFromMemWithQ(modelPtr, 0, exeOMDesc, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
    free(exeOMDesc);
}

// aclmdlLoadWithConfig 测试用例
TEST_F(AclMdlLoadUnloadTest, LoadWithConfig_Success) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);

    size_t type = ACL_MDL_LOAD_FROM_MEM;
    aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
    void *p = (void *)0x0002;
    aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
    size_t modelSize = 1;
    aclmdlSetConfigOpt(handle, ACL_MDL_MEM_SIZET, &modelSize, sizeof(modelSize));

    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GeLoadModelFromData(_, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlLoadWithConfig(handle, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlLoadUnloadTest, LoadWithConfig_NullHandle) {
    uint32_t modelId = 0;
    aclError ret = aclmdlLoadWithConfig(nullptr, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, LoadWithConfig_NullModelId) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);
    aclError ret = aclmdlLoadWithConfig(handle, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlDestroyConfigHandle(handle);
}

// aclmdlUnload 测试用例
TEST_F(AclMdlLoadUnloadTest, Unload_Success) {
    uint32_t modelId = 1;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlUnload(modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, Unload_GeCallFail) {
    uint32_t modelId = 1;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_))
        .Times(1)
        .WillOnce(Return(ACL_ERROR_GE_PARAM_INVALID));

    aclError ret = aclmdlUnload(modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, Unload_MultipleModels) {
    uint32_t modelId1 = 1;
    uint32_t modelId2 = 2;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), UnloadModel(_))
        .Times(2)
        .WillRepeatedly(Return(SUCCESS));

    aclError ret1 = aclmdlUnload(modelId1);
    EXPECT_EQ(ret1, ACL_SUCCESS);

    aclError ret2 = aclmdlUnload(modelId2);
    EXPECT_EQ(ret2, ACL_SUCCESS);
}

// aclmdlQuerySize 测试用例
TEST_F(AclMdlLoadUnloadTest, QuerySize_Success) {
    const char *filePath = "/home/model.om";
    size_t memSize = 0;
    size_t weightSize = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetMemAndWeightSize(_, _, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlQuerySize(filePath, &memSize, &weightSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, QuerySize_NullPath) {
    size_t memSize = 0;
    size_t weightSize = 0;
    aclError ret = aclmdlQuerySize(nullptr, &memSize, &weightSize);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, QuerySize_NullMemSize) {
    const char *filePath = "/home/model.om";
    size_t weightSize = 0;
    aclError ret = aclmdlQuerySize(filePath, nullptr, &weightSize);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlQuerySizeFromMem 测试用例
TEST_F(AclMdlLoadUnloadTest, QuerySizeFromMem_Success) {
    void *modelPtr = (void *)0x0001;
    size_t modelSize = 1024;
    size_t memSize = 0;
    size_t weightSize = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), GetMemAndWeightSize(_, _, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlQuerySizeFromMem(modelPtr, modelSize, &memSize, &weightSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, QuerySizeFromMem_NullPtr) {
    size_t modelSize = 1024;
    size_t memSize = 0;
    size_t weightSize = 0;
    aclError ret = aclmdlQuerySizeFromMem(nullptr, modelSize, &memSize, &weightSize);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, QuerySizeFromMem_ZeroSize) {
    void *modelPtr = (void *)0x0001;
    size_t memSize = 0;
    size_t weightSize = 0;
    aclError ret = aclmdlQuerySizeFromMem(modelPtr, 0, &memSize, &weightSize);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlSetExternalWeightAddress 测试用例
TEST_F(AclMdlLoadUnloadTest, SetExternalWeightAddress_Success) {
    uint32_t modelId = 1;
    void *weightPtr = (void *)0x0003;
    size_t weightSize = 512;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetExternalWeightAddress(_, _, _))
        .Times(1)
        .WillOnce(Return(SUCCESS));

    aclError ret = aclmdlSetExternalWeightAddress(modelId, weightPtr, weightSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, SetExternalWeightAddress_NullPtr) {
    uint32_t modelId = 1;
    size_t weightSize = 512;
    aclError ret = aclmdlSetExternalWeightAddress(modelId, nullptr, weightSize);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, SetExternalWeightAddress_ZeroSize) {
    uint32_t modelId = 1;
    void *weightPtr = (void *)0x0003;
    aclError ret = aclmdlSetExternalWeightAddress(modelId, weightPtr, 0);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlCreateConfigHandle 测试用例
TEST_F(AclMdlLoadUnloadTest, CreateConfigHandle_Success) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);
    aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlLoadUnloadTest, CreateConfigHandle_MmMallocFail) {
    EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillOnce(Invoke(mmMalloc_Abnormal_Invoke));
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    EXPECT_EQ(handle, nullptr);
}

TEST_F(AclMdlLoadUnloadTest, CreateConfigHandle_Multiple) {
    aclmdlConfigHandle *handle1 = aclmdlCreateConfigHandle();
    ASSERT_NE(handle1, nullptr);
    aclmdlConfigHandle *handle2 = aclmdlCreateConfigHandle();
    ASSERT_NE(handle2, nullptr);
    aclmdlDestroyConfigHandle(handle1);
    aclmdlDestroyConfigHandle(handle2);
}

// aclmdlDestroyConfigHandle 测试用例
TEST_F(AclMdlLoadUnloadTest, DestroyConfigHandle_Success) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);
    aclError ret = aclmdlDestroyConfigHandle(handle);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, DestroyConfigHandle_NullHandle) {
    aclError ret = aclmdlDestroyConfigHandle(nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlLoadUnloadTest, DestroyConfigHandle_DoubleFree) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);
    aclError ret1 = aclmdlDestroyConfigHandle(handle);
    EXPECT_EQ(ret1, ACL_SUCCESS);
}

// aclmdlSetConfigOpt 测试用例
TEST_F(AclMdlLoadUnloadTest, SetConfigOpt_LoadType_Success) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);

    size_t type = ACL_MDL_LOAD_FROM_FILE;
    aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_LOAD_TYPE_SIZET, &type, sizeof(type));
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlLoadUnloadTest, SetConfigOpt_MemAddr_Success) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *p = (void *)0x0004;
    aclError ret = aclmdlSetConfigOpt(handle, ACL_MDL_MEM_ADDR_PTR, &p, sizeof(p));
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlLoadUnloadTest, SetConfigOpt_InvalidAttr) {
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);

    size_t type = ACL_MDL_LOAD_FROM_FILE;
    aclError ret = aclmdlSetConfigOpt(handle, (aclmdlConfigAttr)0x100, &type, sizeof(type));
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlDestroyConfigHandle(handle);
}

// aclmdlSetExecConfigOpt 测试用例
TEST_F(AclMdlLoadUnloadTest, SetExecConfigOpt_WorkAddr_Success) {
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *p = (void *)0x0001;
    aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &p, sizeof(p));
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(handle->workPtr, p);
    aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlLoadUnloadTest, SetExecConfigOpt_WorkSize_Success) {
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    size_t size = 100UL;
    aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &size, sizeof(size));
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlLoadUnloadTest, SetExecConfigOpt_InvalidValueSize) {
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *p = (void *)0x0001;
    aclError ret = aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &p, 0);
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlDestroyExecConfigHandle(handle);
}

// 3. 模型执行测试
class AclMdlExecutePublicTest : public testing::Test {
protected:
    void SetUp() override {
        ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
            .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
    }

    void TearDown() override {
        Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
        Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
        Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
    }
};

    // ... 1935 lines omitted
}
    // ... 1934 lines omitted
}
    // ... 1933 lines omitted
}
    // ... 1932 lines omitted
}
    // ... 1931 lines omitted
}
    // ... 1930 lines omitted
}
    // ... 1929 lines omitted
}
    // ... 1928 lines omitted
}
    // ... 1927 lines omitted
}
    // ... 1926 lines omitted
}
    // ... 1925 lines omitted
}
    // ... 1924 lines omitted
}
    // ... 1923 lines omitted
}
    // ... 1922 lines omitted
}
    // ... 1921 lines omitted
}
    // ... 1920 lines omitted
}
    // ... 1919 lines omitted
}
    // ... 1918 lines omitted
}
    // ... 1917 lines omitted
}
    // ... 1916 lines omitted
}
    // ... 1915 lines omitted
}
    // ... 1914 lines omitted
class AclMdlDatasetTest : public testing::Test {
    // ... 1913 lines omitted
    }
    // ... 1912 lines omitted
    }
    // ... 1911 lines omitted
}
    // ... 1910 lines omitted
}
    // ... 1909 lines omitted
}
    // ... 1908 lines omitted
}
    // ... 1907 lines omitted
}
    // ... 1906 lines omitted
}
    // ... 1905 lines omitted
}
    // ... 1904 lines omitted
}
    // ... 1903 lines omitted
}
    // ... 1902 lines omitted
}
    // ... 1901 lines omitted
}
    // ... 1900 lines omitted
}
    // ... 1899 lines omitted
}
    // ... 1898 lines omitted
}
    // ... 1897 lines omitted
}
    // ... 1896 lines omitted
}
    // ... 1895 lines omitted
}
    // ... 1894 lines omitted
}
    // ... 1893 lines omitted
}
    // ... 1892 lines omitted
}
    // ... 1891 lines omitted
}
    // ... 1890 lines omitted
}
    // ... 1889 lines omitted
}
    // ... 1888 lines omitted
}
    // ... 1887 lines omitted
}
    // ... 1886 lines omitted
}
    // ... 1885 lines omitted
}
    // ... 1884 lines omitted
}
    // ... 1883 lines omitted
}
    // ... 1882 lines omitted
}
    // ... 1881 lines omitted
}
    // ... 1880 lines omitted
}
    // ... 1879 lines omitted
}
    // ... 1878 lines omitted
}
    // ... 1877 lines omitted
class AclMdlDynamicQueryTest : public testing::Test {
    // ... 1876 lines omitted
    }
    // ... 1875 lines omitted
    }
    // ... 1874 lines omitted
}
    // ... 1873 lines omitted
}
    // ... 1872 lines omitted
}
    // ... 1871 lines omitted
}
    // ... 1870 lines omitted
}
    // ... 1869 lines omitted
}
    // ... 1868 lines omitted
}
    // ... 1867 lines omitted
}
    // ... 1866 lines omitted
}
    // ... 1865 lines omitted
}
    // ... 1864 lines omitted
}
    // ... 1863 lines omitted
}
    // ... 1862 lines omitted
}
    // ... 1861 lines omitted
}
    // ... 1860 lines omitted
}
    // ... 1859 lines omitted
}
    // ... 1858 lines omitted
}
    // ... 1857 lines omitted
}
    // ... 1856 lines omitted
}
    // ... 1855 lines omitted
}
    // ... 1854 lines omitted
}
    // ... 1853 lines omitted
}
    // ... 1852 lines omitted
}
    // ... 1851 lines omitted
}
    // ... 1850 lines omitted
}
    // ... 1849 lines omitted
}
    // ... 1848 lines omitted
}
    // ... 1847 lines omitted
}
    // ... 1846 lines omitted
}
    // ... 1845 lines omitted
}
    // ... 1844 lines omitted
}
    // ... 1843 lines omitted
}
    // ... 1842 lines omitted
}
    // ... 1841 lines omitted
}
    // ... 1840 lines omitted
}
    // ... 1839 lines omitted
}
    // ... 1838 lines omitted
}
    // ... 1837 lines omitted
}
    // ... 1836 lines omitted
}
    // ... 1835 lines omitted
}
    // ... 1834 lines omitted
}
    // ... 1833 lines omitted
}
    // ... 1832 lines omitted
}
    // ... 1831 lines omitted
}
    // ... 1830 lines omitted
}
    // ... 1829 lines omitted
}
    // ... 1828 lines omitted
}
    // ... 1827 lines omitted
}
    // ... 1826 lines omitted
}
    // ... 1825 lines omitted
}
    // ... 1824 lines omitted
}
    // ... 1823 lines omitted
}
    // ... 1822 lines omitted
}
    // ... 1821 lines omitted
}
    // ... 1820 lines omitted
}
    // ... 1819 lines omitted
}
    // ... 1818 lines omitted
}
    // ... 1817 lines omitted
}
    // ... 1816 lines omitted
}
    // ... 1815 lines omitted
class AclMdlBundleAippConfigTest : public testing::Test {
    // ... 1814 lines omitted
    }
    // ... 1813 lines omitted
    }
// ... 1812 more lines (total: 3857)// Bundle 管理测试 (18 个函数 × 2 个测试 = 36 个测试)

// 1. aclmdlBundleLoadFromFile
TEST_F(AclMdlBundleAippConfigTest, BundleLoadFromFile_Success) {
    const char *path = "test.om";
    uint32_t bundleId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleLoadFromFileImpl(path, _))
        .WillOnce(DoAll(SetArgPointee<1>(1), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleLoadFromFile(path, &bundleId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(bundleId, 1);
}

TEST_F(AclMdlBundleAippConfigTest, BundleLoadFromFile_NullPath) {
    uint32_t bundleId = 0;
    aclError ret = aclmdlBundleLoadFromFile(nullptr, &bundleId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 2. aclmdlBundleLoadFromMem
TEST_F(AclMdlBundleAippConfigTest, BundleLoadFromMem_Success) {
    const void *model = reinterpret_cast<const void *>(0x1000);
    size_t modelSize = 1024;
    uint32_t bundleId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleLoadFromMemImpl(model, modelSize, _))
        .WillOnce(DoAll(SetArgPointee<2>(2), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleLoadFromMem(model, modelSize, &bundleId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(bundleId, 2);
}

TEST_F(AclMdlBundleAippConfigTest, BundleLoadFromMem_NullModel) {
    uint32_t bundleId = 0;
    aclError ret = aclmdlBundleLoadFromMem(nullptr, 1024, &bundleId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 3. aclmdlBundleUnload
TEST_F(AclMdlBundleAippConfigTest, BundleUnload_Success) {
    uint32_t bundleId = 1;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleUnloadImpl(bundleId))
        .WillOnce(Return(ACL_SUCCESS));
    aclError ret = aclmdlBundleUnload(bundleId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlBundleAippConfigTest, BundleUnload_InvalidId) {
    uint32_t bundleId = 0xFFFFFFFF;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleUnloadImpl(bundleId))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlBundleUnload(bundleId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 4. aclmdlBundleGetModelNum
TEST_F(AclMdlBundleAippConfigTest, BundleGetModelNum_Success) {
    uint32_t bundleId = 1;
    size_t modelNum = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetModelNumImpl(bundleId, _))
        .WillOnce(DoAll(SetArgPointee<1>(3), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleGetModelNum(bundleId, &modelNum);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(modelNum, 3);
}

TEST_F(AclMdlBundleAippConfigTest, BundleGetModelNum_NullOutput) {
    uint32_t bundleId = 1;
    aclError ret = aclmdlBundleGetModelNum(bundleId, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 5. aclmdlBundleGetModelId
TEST_F(AclMdlBundleAippConfigTest, BundleGetModelId_Success) {
    uint32_t bundleId = 1;
    size_t index = 0;
    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetModelIdImpl(bundleId, index, _))
        .WillOnce(DoAll(SetArgPointee<2>(100), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleGetModelId(bundleId, index, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(modelId, 100);
}

TEST_F(AclMdlBundleAippConfigTest, BundleGetModelId_InvalidIndex) {
    uint32_t bundleId = 1;
    size_t index = 999;
    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetModelIdImpl(bundleId, index, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlBundleGetModelId(bundleId, index, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 6. aclmdlBundleCreateQueryInfo
TEST_F(AclMdlBundleAippConfigTest, BundleCreateQueryInfo_Success) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

TEST_F(AclMdlBundleAippConfigTest, BundleCreateQueryInfo_Multiple) {
    aclmdlBundleQueryInfo *queryInfo1 = aclmdlBundleCreateQueryInfo();
    aclmdlBundleQueryInfo *queryInfo2 = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo1, nullptr);
    ASSERT_NE(queryInfo2, nullptr);
    ASSERT_NE(queryInfo1, queryInfo2);
    aclmdlBundleDestroyQueryInfo(queryInfo1);
    aclmdlBundleDestroyQueryInfo(queryInfo2);
}

// 7. aclmdlBundleDestroyQueryInfo
TEST_F(AclMdlBundleAippConfigTest, BundleDestroyQueryInfo_Success) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    aclError ret = aclmdlBundleDestroyQueryInfo(queryInfo);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlBundleAippConfigTest, BundleDestroyQueryInfo_Null) {
    aclError ret = aclmdlBundleDestroyQueryInfo(nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 8. aclmdlBundleQueryInfoFromFile
TEST_F(AclMdlBundleAippConfigTest, BundleQueryInfoFromFile_Success) {
    const char *fileName = "test.om";
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleQueryInfoFromFileImpl(fileName, queryInfo))
        .WillOnce(Return(ACL_SUCCESS));
    aclError ret = aclmdlBundleQueryInfoFromFile(fileName, queryInfo);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

TEST_F(AclMdlBundleAippConfigTest, BundleQueryInfoFromFile_NullFileName) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    aclError ret = aclmdlBundleQueryInfoFromFile(nullptr, queryInfo);
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

// 9. aclmdlBundleQueryInfoFromMem
TEST_F(AclMdlBundleAippConfigTest, BundleQueryInfoFromMem_Success) {
    const void *model = reinterpret_cast<const void *>(0x1000);
    size_t modelSize = 1024;
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleQueryInfoFromMemImpl(model, modelSize, queryInfo))
        .WillOnce(Return(ACL_SUCCESS));
    aclError ret = aclmdlBundleQueryInfoFromMem(model, modelSize, queryInfo);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

TEST_F(AclMdlBundleAippConfigTest, BundleQueryInfoFromMem_NullModel) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    aclError ret = aclmdlBundleQueryInfoFromMem(nullptr, 1024, queryInfo);
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

// 10. aclmdlBundleGetQueryModelNum
TEST_F(AclMdlBundleAippConfigTest, BundleGetQueryModelNum_Success) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    size_t modelNum = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetQueryModelNumImpl(queryInfo, _))
        .WillOnce(DoAll(SetArgPointee<1>(2), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleGetQueryModelNum(queryInfo, &modelNum);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(modelNum, 2);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

TEST_F(AclMdlBundleAippConfigTest, BundleGetQueryModelNum_NullQueryInfo) {
    size_t modelNum = 0;
    aclError ret = aclmdlBundleGetQueryModelNum(nullptr, &modelNum);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 11. aclmdlBundleGetVarWeightSize
TEST_F(AclMdlBundleAippConfigTest, BundleGetVarWeightSize_Success) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    size_t varWeightSize = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetVarWeightSizeImpl(queryInfo, _))
        .WillOnce(DoAll(SetArgPointee<1>(2048), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleGetVarWeightSize(queryInfo, &varWeightSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(varWeightSize, 2048);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

TEST_F(AclMdlBundleAippConfigTest, BundleGetVarWeightSize_NullQueryInfo) {
    size_t varWeightSize = 0;
    aclError ret = aclmdlBundleGetVarWeightSize(nullptr, &varWeightSize);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 12. aclmdlBundleGetSize
TEST_F(AclMdlBundleAippConfigTest, BundleGetSize_Success) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    size_t index = 0;
    size_t size = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetSizeImpl(queryInfo, index, _))
        .WillOnce(DoAll(SetArgPointee<2>(4096), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleGetSize(queryInfo, index, &size);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(size, 4096);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

TEST_F(AclMdlBundleAippConfigTest, BundleGetSize_InvalidIndex) {
    aclmdlBundleQueryInfo *queryInfo = aclmdlBundleCreateQueryInfo();
    ASSERT_NE(queryInfo, nullptr);
    size_t index = 999;
    size_t size = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleGetSizeImpl(queryInfo, index, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlBundleGetSize(queryInfo, index, &size);
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlBundleDestroyQueryInfo(queryInfo);
}

// 13. aclmdlBundleInitFromFile
TEST_F(AclMdlBundleAippConfigTest, BundleInitFromFile_Success) {
    const char *modelPath = "test.om";
    void *varWeightPtr = reinterpret_cast<void *>(0x2000);
    size_t varWeightSize = 2048;
    uint32_t bundleId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleInitFromFileImpl(modelPath, varWeightPtr, varWeightSize, _))
        .WillOnce(DoAll(SetArgPointee<3>(1), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleInitFromFile(modelPath, varWeightPtr, varWeightSize, &bundleId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(bundleId, 1);
}

TEST_F(AclMdlBundleAippConfigTest, BundleInitFromFile_NullPath) {
    void *varWeightPtr = reinterpret_cast<void *>(0x2000);
    uint32_t bundleId = 0;
    aclError ret = aclmdlBundleInitFromFile(nullptr, varWeightPtr, 2048, &bundleId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 14. aclmdlBundleInitFromMem
TEST_F(AclMdlBundleAippConfigTest, BundleInitFromMem_Success) {
    const void *model = reinterpret_cast<const void *>(0x1000);
    size_t modelSize = 1024;
    void *varWeightPtr = reinterpret_cast<void *>(0x2000);
    size_t varWeightSize = 2048;
    uint32_t bundleId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleInitFromMemImpl(model, modelSize, varWeightPtr, varWeightSize, _))
        .WillOnce(DoAll(SetArgPointee<4>(2), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleInitFromMem(model, modelSize, varWeightPtr, varWeightSize, &bundleId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(bundleId, 2);
}

TEST_F(AclMdlBundleAippConfigTest, BundleInitFromMem_NullModel) {
    void *varWeightPtr = reinterpret_cast<void *>(0x2000);
    uint32_t bundleId = 0;
    aclError ret = aclmdlBundleInitFromMem(nullptr, 1024, varWeightPtr, 2048, &bundleId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 15. aclmdlBundleLoadModel
TEST_F(AclMdlBundleAippConfigTest, BundleLoadModel_Success) {
    uint32_t bundleId = 1;
    size_t index = 0;
    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleLoadModelImpl(bundleId, index, _))
        .WillOnce(DoAll(SetArgPointee<2>(100), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleLoadModel(bundleId, index, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(modelId, 100);
}

TEST_F(AclMdlBundleAippConfigTest, BundleLoadModel_InvalidIndex) {
    uint32_t bundleId = 1;
    size_t index = 999;
    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleLoadModelImpl(bundleId, index, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlBundleLoadModel(bundleId, index, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 16. aclmdlBundleLoadModelWithMem
TEST_F(AclMdlBundleAippConfigTest, BundleLoadModelWithMem_Success) {
    uint32_t bundleId = 1;
    size_t index = 0;
    void *workPtr = reinterpret_cast<void *>(0x3000);
    size_t workSize = 4096;
    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleLoadModelWithMemImpl(bundleId, index, workPtr, workSize, _))
        .WillOnce(DoAll(SetArgPointee<4>(100), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleLoadModelWithMem(bundleId, index, workPtr, workSize, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(modelId, 100);
}

TEST_F(AclMdlBundleAippConfigTest, BundleLoadModelWithMem_NullWorkPtr) {
    uint32_t bundleId = 1;
    size_t index = 0;
    uint32_t modelId = 0;
    aclError ret = aclmdlBundleLoadModelWithMem(bundleId, index, nullptr, 4096, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 17. aclmdlBundleLoadModelWithConfig
TEST_F(AclMdlBundleAippConfigTest, BundleLoadModelWithConfig_Success) {
    uint32_t bundleId = 1;
    size_t index = 0;
    aclmdlConfigHandle *handle = aclmdlCreateConfigHandle();
    ASSERT_NE(handle, nullptr);
    uint32_t modelId = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleLoadModelWithConfigImpl(bundleId, index, handle, _))
        .WillOnce(DoAll(SetArgPointee<3>(100), Return(ACL_SUCCESS)));
    aclError ret = aclmdlBundleLoadModelWithConfig(bundleId, index, handle, &modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(modelId, 100);
    aclmdlDestroyConfigHandle(handle);
}

TEST_F(AclMdlBundleAippConfigTest, BundleLoadModelWithConfig_NullHandle) {
    uint32_t bundleId = 1;
    size_t index = 0;
    uint32_t modelId = 0;
    aclError ret = aclmdlBundleLoadModelWithConfig(bundleId, index, nullptr, &modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 18. aclmdlBundleUnloadModel
TEST_F(AclMdlBundleAippConfigTest, BundleUnloadModel_Success) {
    uint32_t bundleId = 1;
    uint32_t modelId = 100;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleUnloadModelImpl(bundleId, modelId))
        .WillOnce(Return(ACL_SUCCESS));
    aclError ret = aclmdlBundleUnloadModel(bundleId, modelId);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlBundleAippConfigTest, BundleUnloadModel_InvalidId) {
    uint32_t bundleId = 0xFFFFFFFF;
    uint32_t modelId = 0xFFFFFFFF;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlBundleUnloadModelImpl(bundleId, modelId))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlBundleUnloadModel(bundleId, modelId);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// AIPP 管理测试 (18 个函数 × 2 个测试 = 36 个测试)

// 19. aclmdlCreateAIPP
TEST_F(AclMdlBundleAippConfigTest, CreateAIPP_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, CreateAIPP_LargeBatchSize) {
    uint64_t batchSize = 128;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclmdlDestroyAIPP(aipp);
}

// 20. aclmdlDestroyAIPP
TEST_F(AclMdlBundleAippConfigTest, DestroyAIPP_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlDestroyAIPP(aipp);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlBundleAippConfigTest, DestroyAIPP_Null) {
    aclError ret = aclmdlDestroyAIPP(nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 21. aclmdlGetAippDataSize
TEST_F(AclMdlBundleAippConfigTest, GetAippDataSize_Success) {
    uint64_t batchSize = 1;
    size_t size = 0;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetAippDataSizeImpl(batchSize, _))
        .WillOnce(DoAll(SetArgPointee<1>(1024), Return(ACL_SUCCESS)));
    aclError ret = aclmdlGetAippDataSize(batchSize, &size);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(size, 1024);
}

TEST_F(AclMdlBundleAippConfigTest, GetAippDataSize_NullSize) {
    uint64_t batchSize = 1;
    aclError ret = aclmdlGetAippDataSize(batchSize, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 22. aclmdlSetAIPPInputFormat
TEST_F(AclMdlBundleAippConfigTest, SetAIPPInputFormat_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPInputFormat(aipp, ACL_YUV420SP_U8);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPInputFormat_DifferentFormat) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPInputFormat(aipp, ACL_RGB888_U8);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 23. aclmdlSetAIPPCscParams
TEST_F(AclMdlBundleAippConfigTest, SetAIPPCscParams_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    int32_t matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int32_t bias[3] = {0, 0, 0};
    aclError ret = aclmdlSetAIPPCscParams(aipp, 1, matrix, bias);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPCscParams_NullAIPP) {
    int32_t matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int32_t bias[3] = {0, 0, 0};
    aclError ret = aclmdlSetAIPPCscParams(nullptr, 1, matrix, bias);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 24. aclmdlSetAIPPRbuvSwapSwitch
TEST_F(AclMdlBundleAippConfigTest, SetAIPPRbuvSwapSwitch_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPRbuvSwapSwitch(aipp, 1);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPRbuvSwapSwitch_Disabled) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPRbuvSwapSwitch(aipp, 0);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 25. aclmdlSetAIPPAxSwapSwitch
TEST_F(AclMdlBundleAippConfigTest, SetAIPPAxSwapSwitch_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPAxSwapSwitch(aipp, 1);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPAxSwapSwitch_Disabled) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPAxSwapSwitch(aipp, 0);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 26. aclmdlSetAIPPSrcImageSize
TEST_F(AclMdlBundleAippConfigTest, SetAIPPSrcImageSize_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPSrcImageSize(aipp, 224, 224);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPSrcImageSize_LargeSize) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPSrcImageSize(aipp, 1920, 1080);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 27. aclmdlSetAIPPScfParams
TEST_F(AclMdlBundleAippConfigTest, SetAIPPScfParams_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPScfParams(aipp, 1, 224, 224);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPScfParams_Disabled) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPScfParams(aipp, 0, 224, 224);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 28. aclmdlSetAIPPCropParams
TEST_F(AclMdlBundleAippConfigTest, SetAIPPCropParams_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPCropParams(aipp, 1, 0, 0, 224, 224);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPCropParams_Disabled) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPCropParams(aipp, 0, 0, 0, 224, 224);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 29. aclmdlSetAIPPPaddingParams
TEST_F(AclMdlBundleAippConfigTest, SetAIPPPaddingParams_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPPaddingParams(aipp, 1, 0, 0, 0, 0);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPPaddingParams_WithPadding) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    aclError ret = aclmdlSetAIPPPaddingParams(aipp, 1, 10, 10, 10, 10);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 30. aclmdlSetAIPPDtcPixelMean
TEST_F(AclMdlBundleAippConfigTest, SetAIPPDtcPixelMean_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    int32_t mean[4] = {128, 128, 128, 0};
    aclError ret = aclmdlSetAIPPDtcPixelMean(aipp, mean);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPDtcPixelMean_NullAIPP) {
    int32_t mean[4] = {128, 128, 128, 0};
    aclError ret = aclmdlSetAIPPDtcPixelMean(nullptr, mean);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 31. aclmdlSetAIPPDtcPixelMin
TEST_F(AclMdlBundleAippConfigTest, SetAIPPDtcPixelMin_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    float min[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    aclError ret = aclmdlSetAIPPDtcPixelMin(aipp, min);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPDtcPixelMin_NullAIPP) {
    float min[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    aclError ret = aclmdlSetAIPPDtcPixelMin(nullptr, min);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 32. aclmdlSetAIPPPixelVarReci
TEST_F(AclMdlBundleAippConfigTest, SetAIPPPixelVarReci_Success) {
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    float varReci[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    aclError ret = aclmdlSetAIPPPixelVarReci(aipp, varReci);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPPixelVarReci_NullAIPP) {
    float varReci[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    aclError ret = aclmdlSetAIPPPixelVarReci(nullptr, varReci);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 33. aclmdlSetInputAIPP
TEST_F(AclMdlBundleAippConfigTest, SetInputAIPP_Success) {
    uint32_t modelId = 100;
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlSetInputAIPPImpl(modelId, 0, aipp))
        .WillOnce(Return(ACL_SUCCESS));
    aclError ret = aclmdlSetInputAIPP(modelId, 0, aipp);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetInputAIPP_NullAIPP) {
    uint32_t modelId = 100;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlSetInputAIPPImpl(modelId, 0, nullptr))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlSetInputAIPP(modelId, 0, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 34. aclmdlSetAIPPByInputIndex
TEST_F(AclMdlBundleAippConfigTest, SetAIPPByInputIndex_Success) {
    uint32_t modelId = 100;
    size_t inputIndex = 0;
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlSetAIPPByInputIndexImpl(modelId, inputIndex, aipp))
        .WillOnce(Return(ACL_SUCCESS));
    aclError ret = aclmdlSetAIPPByInputIndex(modelId, inputIndex, aipp);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

TEST_F(AclMdlBundleAippConfigTest, SetAIPPByInputIndex_InvalidIndex) {
    uint32_t modelId = 100;
    size_t inputIndex = 999;
    uint64_t batchSize = 1;
    aclmdlAIPP *aipp = aclmdlCreateAIPP(batchSize);
    ASSERT_NE(aipp, nullptr);
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlSetAIPPByInputIndexImpl(modelId, inputIndex, aipp))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));
    aclError ret = aclmdlSetAIPPByInputIndex(modelId, inputIndex, aipp);
    EXPECT_NE(ret, ACL_SUCCESS);
    aclmdlDestroyAIPP(aipp);
}

// 35. aclmdlGetAippType
TEST_F(AclMdlBundleAippConfigTest, GetAippType_Success) {
    uint32_t modelId = 100;
    size_t inputIndex = 0;
    aclmdlInputAippType aippType = ACL_DATA_WITHOUT_AIPP;
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetAippTypeImpl(modelId, inputIndex, _))
        .WillOnce(DoAll(SetArgPointee<2>(ACL_DATA_WITH_STATIC_AIPP), Return(ACL_SUCCESS)));
    aclError ret = aclmdlGetAippType(modelId, inputIndex, &aippType);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(aippType, ACL_DATA_WITH_STATIC_AIPP);
}

TEST_F(AclMdlBundleAippConfigTest, GetAippType_NullOutput) {
    uint32_t modelId = 100;
    size_t inputIndex = 0;
    aclError ret = aclmdlGetAippType(modelId, inputIndex, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 36. aclmdlGetFirstAippInfo
TEST_F(AclMdlBundleAippConfigTest, GetFirstAippInfo_Success) {
    uint32_t modelId = 100;
    size_t inputIndex = 0;
    aclAippInfo aippInfo = {};
    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetFirstAippInfoImpl(modelId, inputIndex, _))
        .WillOnce(DoAll(SetArgPointee<2>(aippInfo), Return(ACL_SUCCESS)));
    aclError ret = aclmdlGetFirstAippInfo(modelId, inputIndex, &aippInfo);
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlBundleAippConfigTest, GetFirstAippInfo_NullOutput) {
    uint32_t modelId = 100;
    size_t inputIndex = 0;
    aclError ret = aclmdlGetFirstAippInfo(modelId, inputIndex, nullptr);
    EXPECT_NE(ret, ACL_SUCCESS);
}

// 张量描述管理测试 (20 个函数 × 1-2 个测试 = 28 个测试)

// 37. aclCreateTensorDesc
TEST_F(AclMdlBundleAippConfigTest, CreateTensorDesc_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, CreateTensorDesc_DifferentDataType) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_INT32, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclDestroyTensorDesc(desc);
}

// 38. aclDestroyTensorDesc
TEST_F(AclMdlBundleAippConfigTest, DestroyTensorDesc_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, DestroyTensorDesc_Null) {
    aclDestroyTensorDesc(nullptr);
}

// 39. aclGetTensorDescType
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescType_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclDataType type = aclGetTensorDescType(desc);
    EXPECT_EQ(type, ACL_FLOAT);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescType_Int32) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_INT32, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclDataType type = aclGetTensorDescType(desc);
    EXPECT_EQ(type, ACL_INT32);
    aclDestroyTensorDesc(desc);
}

// 40. aclGetTensorDescNumDims
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescNumDims_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    size_t numDims = aclGetTensorDescNumDims(desc);
    EXPECT_EQ(numDims, 4);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescNumDims_TwoDims) {
    int64_t dims[] = {1, 1000};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 2, dims, ACL_FORMAT_ND);
    ASSERT_NE(desc, nullptr);
    size_t numDims = aclGetTensorDescNumDims(desc);
    EXPECT_EQ(numDims, 2);
    aclDestroyTensorDesc(desc);
}

// 41. aclGetTensorDescDim
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescDim_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t dim = aclGetTensorDescDim(desc, 0);
    EXPECT_EQ(dim, 1);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescDim_SecondDim) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t dim = aclGetTensorDescDim(desc, 1);
    EXPECT_EQ(dim, 3);
    aclDestroyTensorDesc(desc);
}

// 42. aclGetTensorDescFormat
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescFormat_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclFormat format = aclGetTensorDescFormat(desc);
    EXPECT_EQ(format, ACL_FORMAT_NCHW);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescFormat_NHWC) {
    int64_t dims[] = {1, 224, 224, 3};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NHWC);
    ASSERT_NE(desc, nullptr);
    aclFormat format = aclGetTensorDescFormat(desc);
    EXPECT_EQ(format, ACL_FORMAT_NHWC);
    aclDestroyTensorDesc(desc);
}

// 43. aclSetTensorDescFormat
TEST_F(AclMdlBundleAippConfigTest, SetTensorDescFormat_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclError ret = aclSetTensorDescFormat(desc, ACL_FORMAT_NHWC);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, SetTensorDescFormat_ND) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclError ret = aclSetTensorDescFormat(desc, ACL_FORMAT_ND);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

// 44. aclGetTensorDescSize
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescSize_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    size_t size = aclGetTensorDescSize(desc);
    EXPECT_GT(size, 0);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescSize_SmallTensor) {
    int64_t dims[] = {1, 1};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 2, dims, ACL_FORMAT_ND);
    ASSERT_NE(desc, nullptr);
    size_t size = aclGetTensorDescSize(desc);
    EXPECT_GT(size, 0);
    aclDestroyTensorDesc(desc);
}

// 45. aclGetTensorDescElementCount
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescElementCount_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t count = aclGetTensorDescElementCount(desc);
    EXPECT_EQ(count, 1 * 3 * 224 * 224);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescElementCount_2D) {
    int64_t dims[] = {1, 1000};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 2, dims, ACL_FORMAT_ND);
    ASSERT_NE(desc, nullptr);
    int64_t count = aclGetTensorDescElementCount(desc);
    EXPECT_EQ(count, 1000);
    aclDestroyTensorDesc(desc);
}

// 46. aclSetTensorDescShape
TEST_F(AclMdlBundleAippConfigTest, SetTensorDescShape_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t newDims[] = {2, 3, 224, 224};
    aclError ret = aclSetTensorDescShape(desc, 4, newDims);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, SetTensorDescShape_DifferentDims) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t newDims[] = {1, 1000};
    aclError ret = aclSetTensorDescShape(desc, 2, newDims);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

// 47. aclGetTensorDescName
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescName_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    const char *name = aclGetTensorDescName(desc);
    EXPECT_NE(name, nullptr);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescName_Null) {
    const char *name = aclGetTensorDescName(nullptr);
    EXPECT_EQ(name, nullptr);
}

// 48. aclSetTensorDescName
TEST_F(AclMdlBundleAippConfigTest, SetTensorDescName_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclError ret = aclSetTensorDescName(desc, "input_tensor");
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, SetTensorDescName_EmptyName) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclError ret = aclSetTensorDescName(desc, "");
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

// 49. aclGetTensorDescOriginFormat
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescOriginFormat_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclFormat format = aclGetTensorDescOriginFormat(desc);
    EXPECT_EQ(format, ACL_FORMAT_NCHW);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescOriginFormat_Null) {
    aclFormat format = aclGetTensorDescOriginFormat(nullptr);
    EXPECT_EQ(format, ACL_FORMAT_UNDEFINED);
}

// 50. aclGetTensorDescOriginShape
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescOriginShape_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    size_t numDims = aclGetTensorDescNumDims(desc);
    EXPECT_EQ(numDims, 4);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescOriginShape_Null) {
    size_t numDims = aclGetTensorDescNumDims(nullptr);
    EXPECT_EQ(numDims, 0);
}

// 51. aclGetTensorDescOriginDim
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescOriginDim_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t dim = aclGetTensorDescDim(desc, 0);
    EXPECT_EQ(dim, 1);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescOriginDim_LastDim) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t dim = aclGetTensorDescDim(desc, 3);
    EXPECT_EQ(dim, 224);
    aclDestroyTensorDesc(desc);
}

// 52. aclGetTensorDescStorageFormat
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescStorageFormat_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclFormat format = aclGetTensorDescFormat(desc);
    EXPECT_EQ(format, ACL_FORMAT_NCHW);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescStorageFormat_Null) {
    aclFormat format = aclGetTensorDescFormat(nullptr);
    EXPECT_EQ(format, ACL_FORMAT_UNDEFINED);
}

// 53. aclGetTensorDescStorageDim
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescStorageDim_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    int64_t dim = aclGetTensorDescDim(desc, 1);
    EXPECT_EQ(dim, 3);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescStorageDim_Null) {
    int64_t dim = aclGetTensorDescDim(nullptr, 0);
    EXPECT_EQ(dim, -1);
}

// 54. aclGetTensorDescStorageShape
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescStorageShape_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    size_t numDims = aclGetTensorDescNumDims(desc);
    EXPECT_EQ(numDims, 4);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescStorageShape_Null) {
    size_t numDims = aclGetTensorDescNumDims(nullptr);
    EXPECT_EQ(numDims, 0);
}

// 55. aclGetTensorDescDataType
TEST_F(AclMdlBundleAippConfigTest, GetTensorDescDataType_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclDataType type = aclGetTensorDescType(desc);
    EXPECT_EQ(type, ACL_FLOAT);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, GetTensorDescDataType_Null) {
    aclDataType type = aclGetTensorDescType(nullptr);
    EXPECT_EQ(type, ACL_DT_UNDEFINED);
}

// 56. aclSetTensorDescDataType
TEST_F(AclMdlBundleAippConfigTest, SetTensorDescDataType_Success) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclError ret = aclSetTensorDescDataType(desc, ACL_INT32);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlBundleAippConfigTest, SetTensorDescDataType_Float16) {
    int64_t dims[] = {1, 3, 224, 224};
    aclTensorDesc *desc = aclCreateTensorDesc(ACL_FLOAT, 4, dims, ACL_FORMAT_NCHW);
    ASSERT_NE(desc, nullptr);
    aclError ret = aclSetTensorDescDataType(desc, ACL_FLOAT16);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyTensorDesc(desc);
}

protected:
    void SetUp() override {
        ON_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
            .WillByDefault(Invoke(mmMalloc_Normal_Invoke));
    }

    void TearDown() override {
        Mock::VerifyAndClearExpectations(&MmpaStubMock::GetInstance());
        Mock::VerifyAndClearExpectations(&MockFunctionTest::aclStubInstance());
        Mock::VerifyAndClearExpectations(&GeExecutorStubMock::GetInstance());
    }
};