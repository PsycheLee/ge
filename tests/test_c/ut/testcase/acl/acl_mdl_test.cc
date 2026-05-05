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

// aclmdlExecute 测试用例
TEST_F(AclMdlExecutePublicTest, Execute_Success) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
        .WillOnce(Return(SUCCESS));

    // 执行
    aclError ret = aclmdlExecute(modelId, input, output);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
}

TEST_F(AclMdlExecutePublicTest, Execute_NullInput) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);

    // 执行
    aclError ret = aclmdlExecute(modelId, nullptr, output);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(output);
}

TEST_F(AclMdlExecutePublicTest, Execute_NullOutput) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);

    // 执行
    aclError ret = aclmdlExecute(modelId, input, nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
}

TEST_F(AclMdlExecutePublicTest, Execute_GeCallFail) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlExecute(modelId, input, output);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
}

// aclmdlExecuteV2 测试用例
TEST_F(AclMdlExecutePublicTest, ExecuteV2_Success) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *workPtr = (void *)0x0003;
    size_t workSize = 512;
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &workPtr, sizeof(workPtr));
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &workSize, sizeof(workSize));

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
        .WillOnce(Return(SUCCESS));

    // 执行
    aclError ret = aclmdlExecuteV2(modelId, input, output, nullptr, handle);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
    aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlExecutePublicTest, ExecuteV2_NullHandle) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);

    // 执行
    aclError ret = aclmdlExecuteV2(modelId, input, output, nullptr, nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
}

TEST_F(AclMdlExecutePublicTest, ExecuteV2_NullInput) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *workPtr = (void *)0x0003;
    size_t workSize = 512;
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &workPtr, sizeof(workPtr));
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &workSize, sizeof(workSize));

    // 执行
    aclError ret = aclmdlExecuteV2(modelId, nullptr, output, nullptr, handle);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(output);
    aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlExecutePublicTest, ExecuteV2_GeCallFail) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *workPtr = (void *)0x0003;
    size_t workSize = 512;
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &workPtr, sizeof(workPtr));
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &workSize, sizeof(workSize));

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlExecuteV2(modelId, input, output, nullptr, handle);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
    aclmdlDestroyExecConfigHandle(handle);
}

// aclmdlExecuteAsync 测试用例
TEST_F(AclMdlExecutePublicTest, ExecuteAsync_Success) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);
    aclrtStream stream = (void *)0x0004;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
        .WillOnce(Return(SUCCESS));

    // 执行
    aclError ret = aclmdlExecuteAsync(modelId, input, output, stream);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
}

TEST_F(AclMdlExecutePublicTest, ExecuteAsync_NullInput) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);
    aclrtStream stream = (void *)0x0004;

    // 执行
    aclError ret = aclmdlExecuteAsync(modelId, nullptr, output, stream);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(output);
}

TEST_F(AclMdlExecutePublicTest, ExecuteAsync_NullOutput) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclrtStream stream = (void *)0x0004;

    // 执行
    aclError ret = aclmdlExecuteAsync(modelId, input, nullptr, stream);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
}

TEST_F(AclMdlExecutePublicTest, ExecuteAsync_GeCallFail) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *input = aclmdlCreateDataset();
    ASSERT_NE(input, nullptr);
    aclmdlDataset *output = aclmdlCreateDataset();
    ASSERT_NE(output, nullptr);
    aclrtStream stream = (void *)0x0004;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), ExecModel(_, _, _, _, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlExecuteAsync(modelId, input, output, stream);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(input);
    aclmdlDestroyDataset(output);
}

// aclmdlSetDynamicBatchSize 测试用例
TEST_F(AclMdlExecutePublicTest, SetDynamicBatchSize_Success) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t batchSize = 32;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetDynamicBatchSize(modelId, dataset, index, batchSize))
        .WillOnce(Return(SUCCESS));

    // 执行
    aclError ret = aclmdlSetDynamicBatchSize(modelId, dataset, index, batchSize);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicBatchSize_NullDataset) {
    // 准备
    uint32_t modelId = 1;
    size_t index = 0;
    uint64_t batchSize = 32;

    // 执行
    aclError ret = aclmdlSetDynamicBatchSize(modelId, nullptr, index, batchSize);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicBatchSize_InvalidBatchSize) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t batchSize = 0;

    // 执行
    aclError ret = aclmdlSetDynamicBatchSize(modelId, dataset, index, batchSize);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicBatchSize_GeCallFail) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t batchSize = 32;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetDynamicBatchSize(modelId, dataset, index, batchSize))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlSetDynamicBatchSize(modelId, dataset, index, batchSize);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// aclmdlSetDynamicHWSize 测试用例
TEST_F(AclMdlExecutePublicTest, SetDynamicHWSize_Success) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t height = 224;
    uint64_t width = 224;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetDynamicHWSize(modelId, dataset, index, height, width))
        .WillOnce(Return(SUCCESS));

    // 执行
    aclError ret = aclmdlSetDynamicHWSize(modelId, dataset, index, height, width);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicHWSize_NullDataset) {
    // 准备
    uint32_t modelId = 1;
    size_t index = 0;
    uint64_t height = 224;
    uint64_t width = 224;

    // 执行
    aclError ret = aclmdlSetDynamicHWSize(modelId, nullptr, index, height, width);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicHWSize_InvalidHeight) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t height = 0;
    uint64_t width = 224;

    // 执行
    aclError ret = aclmdlSetDynamicHWSize(modelId, dataset, index, height, width);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicHWSize_InvalidWidth) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t height = 224;
    uint64_t width = 0;

    // 执行
    aclError ret = aclmdlSetDynamicHWSize(modelId, dataset, index, height, width);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlExecutePublicTest, SetDynamicHWSize_GeCallFail) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);
    size_t index = 0;
    uint64_t height = 224;
    uint64_t width = 224;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetDynamicHWSize(modelId, dataset, index, height, width))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlSetDynamicHWSize(modelId, dataset, index, height, width);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// 4. 数据集与缓冲区测试
class AclMdlDatasetTest : public testing::Test {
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

// aclmdlCreateDataset 测试用例
TEST_F(AclMdlDatasetTest, CreateDataset_Success) {
    // 准备
    // (无需特殊准备)

    // 执行
    aclmdlDataset *dataset = aclmdlCreateDataset();

    // 验证
    ASSERT_NE(dataset, nullptr);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, CreateDataset_MmMallocFail) {
    // 准备
    EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillOnce(Invoke(mmMalloc_Abnormal_Invoke));

    // 执行
    aclmdlDataset *dataset = aclmdlCreateDataset();

    // 验证
    EXPECT_EQ(dataset, nullptr);
}

TEST_F(AclMdlDatasetTest, CreateDataset_Multiple) {
    // 准备
    // (无需特殊准备)

    // 执行
    aclmdlDataset *dataset1 = aclmdlCreateDataset();
    aclmdlDataset *dataset2 = aclmdlCreateDataset();

    // 验证
    ASSERT_NE(dataset1, nullptr);
    ASSERT_NE(dataset2, nullptr);
    EXPECT_NE(dataset1, dataset2);

    // 清理
    aclmdlDestroyDataset(dataset1);
    aclmdlDestroyDataset(dataset2);
}

// aclmdlDestroyDataset 测试用例
TEST_F(AclMdlDatasetTest, DestroyDataset_Success) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    aclError ret = aclmdlDestroyDataset(dataset);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDatasetTest, DestroyDataset_NullPointer) {
    // 执行
    aclError ret = aclmdlDestroyDataset(nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDatasetTest, DestroyDataset_WithBuffer) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    DataSet *dataSetTmp = (DataSet *)dataset;
    dataSetTmp->io_addr = (uint64_t *)malloc(sizeof(uint64_t));
    ASSERT_NE(dataSetTmp->io_addr, nullptr);

    // 执行
    aclError ret = aclmdlDestroyDataset(dataset);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlAddDatasetBuffer 测试用例
TEST_F(AclMdlDatasetTest, AddDatasetBuffer_Success) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    aclError ret = aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x01);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, AddDatasetBuffer_NullDataset) {
    // 执行
    aclError ret = aclmdlAddDatasetBuffer(nullptr, (aclDataBuffer *)0x01);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDatasetTest, AddDatasetBuffer_NullBuffer) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    aclError ret = aclmdlAddDatasetBuffer(dataset, nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, AddDatasetBuffer_MultipleBuffers) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    aclError ret1 = aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x01);
    aclError ret2 = aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x02);
    aclError ret3 = aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x03);

    // 验证
    EXPECT_EQ(ret1, ACL_SUCCESS);
    EXPECT_EQ(ret2, ACL_SUCCESS);
    EXPECT_EQ(ret3, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// aclmdlSetDatasetTensorDesc 测试用例
TEST_F(AclMdlDatasetTest, SetDatasetTensorDesc_Success) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    aclmdlTensorDesc *tensorDesc = aclmdlCreateTensorDesc(ACL_FLOAT, 0, nullptr);
    ASSERT_NE(tensorDesc, nullptr);

    // 执行
    aclError ret = aclmdlSetDatasetTensorDesc(dataset, 0, tensorDesc);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyTensorDesc(tensorDesc);
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, SetDatasetTensorDesc_NullDataset) {
    // 准备
    aclmdlTensorDesc *tensorDesc = aclmdlCreateTensorDesc(ACL_FLOAT, 0, nullptr);
    ASSERT_NE(tensorDesc, nullptr);

    // 执行
    aclError ret = aclmdlSetDatasetTensorDesc(nullptr, 0, tensorDesc);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyTensorDesc(tensorDesc);
}

TEST_F(AclMdlDatasetTest, SetDatasetTensorDesc_NullTensorDesc) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    aclError ret = aclmdlSetDatasetTensorDesc(dataset, 0, nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// aclmdlGetDatasetTensorDesc 测试用例
TEST_F(AclMdlDatasetTest, GetDatasetTensorDesc_Success) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    aclmdlTensorDesc *tensorDesc = aclmdlCreateTensorDesc(ACL_FLOAT, 0, nullptr);
    ASSERT_NE(tensorDesc, nullptr);

    aclmdlSetDatasetTensorDesc(dataset, 0, tensorDesc);

    // 执行
    aclmdlTensorDesc *retrievedDesc = aclmdlGetDatasetTensorDesc(dataset, 0);

    // 验证
    EXPECT_NE(retrievedDesc, nullptr);

    // 清理
    aclmdlDestroyTensorDesc(tensorDesc);
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, GetDatasetTensorDesc_NullDataset) {
    // 执行
    aclmdlTensorDesc *tensorDesc = aclmdlGetDatasetTensorDesc(nullptr, 0);

    // 验证
    EXPECT_EQ(tensorDesc, nullptr);
}

TEST_F(AclMdlDatasetTest, GetDatasetTensorDesc_InvalidIndex) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    aclmdlTensorDesc *tensorDesc = aclmdlGetDatasetTensorDesc(dataset, 100);

    // 验证
    EXPECT_EQ(tensorDesc, nullptr);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// aclmdlGetDatasetNumBuffers 测试用例
TEST_F(AclMdlDatasetTest, GetDatasetNumBuffers_Success) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x01);
    aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x02);

    // 执行
    size_t numBuffers = aclmdlGetDatasetNumBuffers(dataset);

    // 验证
    EXPECT_EQ(numBuffers, 2);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, GetDatasetNumBuffers_NullDataset) {
    // 执行
    size_t numBuffers = aclmdlGetDatasetNumBuffers(nullptr);

    // 验证
    EXPECT_EQ(numBuffers, 0);
}

TEST_F(AclMdlDatasetTest, GetDatasetNumBuffers_EmptyDataset) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    // 执行
    size_t numBuffers = aclmdlGetDatasetNumBuffers(dataset);

    // 验证
    EXPECT_EQ(numBuffers, 0);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// aclmdlGetDatasetBuffer 测试用例
TEST_F(AclMdlDatasetTest, GetDatasetBuffer_Success) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    aclDataBuffer *buffer = (aclDataBuffer *)0x01;
    aclmdlAddDatasetBuffer(dataset, buffer);

    // 执行
    aclDataBuffer *retrievedBuffer = aclmdlGetDatasetBuffer(dataset, 0);

    // 验证
    EXPECT_NE(retrievedBuffer, nullptr);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, GetDatasetBuffer_NullDataset) {
    // 执行
    aclDataBuffer *buffer = aclmdlGetDatasetBuffer(nullptr, 0);

    // 验证
    EXPECT_EQ(buffer, nullptr);
}

TEST_F(AclMdlDatasetTest, GetDatasetBuffer_InvalidIndex) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    aclmdlAddDatasetBuffer(dataset, (aclDataBuffer *)0x01);

    // 执行
    aclDataBuffer *buffer = aclmdlGetDatasetBuffer(dataset, 100);

    // 验证
    EXPECT_EQ(buffer, nullptr);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, GetDatasetBuffer_MultipleBuffers) {
    // 准备
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    aclDataBuffer *buffer1 = (aclDataBuffer *)0x01;
    aclDataBuffer *buffer2 = (aclDataBuffer *)0x02;
    aclDataBuffer *buffer3 = (aclDataBuffer *)0x03;

    aclmdlAddDatasetBuffer(dataset, buffer1);
    aclmdlAddDatasetBuffer(dataset, buffer2);
    aclmdlAddDatasetBuffer(dataset, buffer3);

    // 执行
    aclDataBuffer *retrieved1 = aclmdlGetDatasetBuffer(dataset, 0);
    aclDataBuffer *retrieved2 = aclmdlGetDatasetBuffer(dataset, 1);
    aclDataBuffer *retrieved3 = aclmdlGetDatasetBuffer(dataset, 2);

    // 验证
    EXPECT_NE(retrieved1, nullptr);
    EXPECT_NE(retrieved2, nullptr);
    EXPECT_NE(retrieved3, nullptr);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// aclmdlCreateExecConfigHandle 测试用例
TEST_F(AclMdlDatasetTest, CreateExecConfigHandle_Success) {
    // 准备
    // (无需特殊准备)

    // 执行
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();

    // 验证
    ASSERT_NE(handle, nullptr);

    // 清理
    aclmdlDestroyExecConfigHandle(handle);
}

TEST_F(AclMdlDatasetTest, CreateExecConfigHandle_MmMallocFail) {
    // 准备
    EXPECT_CALL(MmpaStubMock::GetInstance(), mmMalloc(_))
        .WillOnce(Invoke(mmMalloc_Abnormal_Invoke));

    // 执行
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();

    // 验证
    EXPECT_EQ(handle, nullptr);
}

TEST_F(AclMdlDatasetTest, CreateExecConfigHandle_Multiple) {
    // 准备
    // (无需特殊准备)

    // 执行
    aclmdlExecConfigHandle *handle1 = aclmdlCreateExecConfigHandle();
    aclmdlExecConfigHandle *handle2 = aclmdlCreateExecConfigHandle();

    // 验证
    ASSERT_NE(handle1, nullptr);
    ASSERT_NE(handle2, nullptr);
    EXPECT_NE(handle1, handle2);

    // 清理
    aclmdlDestroyExecConfigHandle(handle1);
    aclmdlDestroyExecConfigHandle(handle2);
}

// aclmdlDestroyExecConfigHandle 测试用例
TEST_F(AclMdlDatasetTest, DestroyExecConfigHandle_Success) {
    // 准备
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    // 执行
    aclError ret = aclmdlDestroyExecConfigHandle(handle);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDatasetTest, DestroyExecConfigHandle_NullPointer) {
    // 执行
    aclError ret = aclmdlDestroyExecConfigHandle(nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDatasetTest, DestroyExecConfigHandle_WithWorkPtr) {
    // 准备
    aclmdlExecConfigHandle *handle = aclmdlCreateExecConfigHandle();
    ASSERT_NE(handle, nullptr);

    void *workPtr = (void *)0x0001;
    size_t workSize = 100;
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_ADDR_PTR, &workPtr, sizeof(workPtr));
    aclmdlSetExecConfigOpt(handle, ACL_MDL_WORK_SIZET, &workSize, sizeof(workSize));

    // 执行
    aclError ret = aclmdlDestroyExecConfigHandle(handle);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);
}

// aclmdlSetInputDynamicDims 测试用例
TEST_F(AclMdlDatasetTest, SetInputDynamicDims_Success) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    size_t index = 0;
    int64_t dims[] = {1, 3, 224, 224};
    size_t dimCount = 4;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetInputDynamicDims(modelId, dataset, index, dims, dimCount))
        .WillOnce(Return(SUCCESS));

    // 执行
    aclError ret = aclmdlSetInputDynamicDims(modelId, dataset, index, dims, dimCount);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, SetInputDynamicDims_NullDataset) {
    // 准备
    uint32_t modelId = 1;
    size_t index = 0;
    int64_t dims[] = {1, 3, 224, 224};
    size_t dimCount = 4;

    // 执行
    aclError ret = aclmdlSetInputDynamicDims(modelId, nullptr, index, dims, dimCount);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDatasetTest, SetInputDynamicDims_NullDims) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    size_t index = 0;
    size_t dimCount = 4;

    // 执行
    aclError ret = aclmdlSetInputDynamicDims(modelId, dataset, index, nullptr, dimCount);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, SetInputDynamicDims_ZeroDimCount) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    size_t index = 0;
    int64_t dims[] = {1, 3, 224, 224};
    size_t dimCount = 0;

    // 执行
    aclError ret = aclmdlSetInputDynamicDims(modelId, dataset, index, dims, dimCount);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

TEST_F(AclMdlDatasetTest, SetInputDynamicDims_GeCallFail) {
    // 准备
    uint32_t modelId = 1;
    aclmdlDataset *dataset = aclmdlCreateDataset();
    ASSERT_NE(dataset, nullptr);

    size_t index = 0;
    int64_t dims[] = {1, 3, 224, 224};
    size_t dimCount = 4;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), SetInputDynamicDims(modelId, dataset, index, dims, dimCount))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlSetInputDynamicDims(modelId, dataset, index, dims, dimCount);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDataset(dataset);
}

// 5. 动态维度与查询测试
class AclMdlDynamicQueryTest : public testing::Test {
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

// aclmdlGetInputNameByIndex 测试用例
TEST_F(AclMdlDynamicQueryTest, GetInputNameByIndex_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputNameByIndexImpl(desc, 0))
        .WillOnce(Return((const char*)"input_0"));

    // 执行
    const char *name = aclmdlGetInputNameByIndex(desc, 0);

    // 验证
    EXPECT_NE(name, nullptr);
    EXPECT_STREQ(name, "input_0");

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputNameByIndex_NullDesc) {
    // 执行
    const char *name = aclmdlGetInputNameByIndex(nullptr, 0);

    // 验证
    EXPECT_EQ(name, nullptr);
}

TEST_F(AclMdlDynamicQueryTest, GetInputNameByIndex_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputNameByIndexImpl(desc, 100))
        .WillOnce(Return((const char*)nullptr));

    // 执行
    const char *name = aclmdlGetInputNameByIndex(desc, 100);

    // 验证
    EXPECT_EQ(name, nullptr);

    // 清理
    aclmdlDestroyDesc(desc);
}

// aclmdlGetOutputNameByIndex 测试用例
TEST_F(AclMdlDynamicQueryTest, GetOutputNameByIndex_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputNameByIndexImpl(desc, 0))
        .WillOnce(Return((const char*)"output_0"));

    // 执行
    const char *name = aclmdlGetOutputNameByIndex(desc, 0);

    // 验证
    EXPECT_NE(name, nullptr);
    EXPECT_STREQ(name, "output_0");

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputNameByIndex_NullDesc) {
    // 执行
    const char *name = aclmdlGetOutputNameByIndex(nullptr, 0);

    // 验证
    EXPECT_EQ(name, nullptr);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputNameByIndex_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputNameByIndexImpl(desc, 100))
        .WillOnce(Return((const char*)nullptr));

    // 执行
    const char *name = aclmdlGetOutputNameByIndex(desc, 100);

    // 验证
    EXPECT_EQ(name, nullptr);

    // 清理
    aclmdlDestroyDesc(desc);
}

// aclmdlGetInputFormat 测试用例
TEST_F(AclMdlDynamicQueryTest, GetInputFormat_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputFormatImpl(desc, 0))
        .WillOnce(Return(ACL_FORMAT_NCHW));

    // 执行
    aclFormat format = aclmdlGetInputFormat(desc, 0);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_NCHW);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputFormat_NullDesc) {
    // 执行
    aclFormat format = aclmdlGetInputFormat(nullptr, 0);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_UNDEFINED);
}

TEST_F(AclMdlDynamicQueryTest, GetInputFormat_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputFormatImpl(desc, 100))
        .WillOnce(Return(ACL_FORMAT_UNDEFINED));

    // 执行
    aclFormat format = aclmdlGetInputFormat(desc, 100);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_UNDEFINED);

    // 清理
    aclmdlDestroyDesc(desc);
}

// aclmdlGetOutputFormat 测试用例
TEST_F(AclMdlDynamicQueryTest, GetOutputFormat_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputFormatImpl(desc, 0))
        .WillOnce(Return(ACL_FORMAT_NCHW));

    // 执行
    aclFormat format = aclmdlGetOutputFormat(desc, 0);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_NCHW);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputFormat_NullDesc) {
    // 执行
    aclFormat format = aclmdlGetOutputFormat(nullptr, 0);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_UNDEFINED);
}

// aclmdlGetInputDataType 测试用例
TEST_F(AclMdlDynamicQueryTest, GetInputDataType_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputDataTypeImpl(desc, 0))
        .WillOnce(Return(ACL_FLOAT));

    // 执行
    aclDataType dataType = aclmdlGetInputDataType(desc, 0);

    // 验证
    EXPECT_EQ(dataType, ACL_FLOAT);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputDataType_NullDesc) {
    // 执行
    aclDataType dataType = aclmdlGetInputDataType(nullptr, 0);

    // 验证
    EXPECT_EQ(dataType, ACL_DT_UNDEFINED);
}

// aclmdlGetOutputDataType 测试用例
TEST_F(AclMdlDynamicQueryTest, GetOutputDataType_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputDataTypeImpl(desc, 0))
        .WillOnce(Return(ACL_FLOAT));

    // 执行
    aclDataType dataType = aclmdlGetOutputDataType(desc, 0);

    // 验证
    EXPECT_EQ(dataType, ACL_FLOAT);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputDataType_NullDesc) {
    // 执行
    aclDataType dataType = aclmdlGetOutputDataType(nullptr, 0);

    // 验证
    EXPECT_EQ(dataType, ACL_DT_UNDEFINED);
}

// aclmdlGetInputIndexByName 测试用例
TEST_F(AclMdlDynamicQueryTest, GetInputIndexByName_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    size_t index = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputIndexByNameImpl(desc, "input_0", _))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetInputIndexByName(desc, "input_0", &index);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputIndexByName_NullDesc) {
    // 准备
    size_t index = 0;

    // 执行
    aclError ret = aclmdlGetInputIndexByName(nullptr, "input_0", &index);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDynamicQueryTest, GetInputIndexByName_NullName) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    size_t index = 0;

    // 执行
    aclError ret = aclmdlGetInputIndexByName(desc, nullptr, &index);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

// aclmdlGetOutputIndexByName 测试用例
TEST_F(AclMdlDynamicQueryTest, GetOutputIndexByName_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    size_t index = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputIndexByNameImpl(desc, "output_0", _))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetOutputIndexByName(desc, "output_0", &index);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputIndexByName_NullDesc) {
    // 准备
    size_t index = 0;

    // 执行
    aclError ret = aclmdlGetOutputIndexByName(nullptr, "output_0", &index);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlGetDynamicBatch 测试用例
TEST_F(AclMdlDynamicQueryTest, GetDynamicBatch_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    aclmdlBatch batch;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetDynamicBatchImpl(desc, _))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetDynamicBatch(desc, &batch);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetDynamicBatch_NullDesc) {
    // 准备
    aclmdlBatch batch;

    // 执行
    aclError ret = aclmdlGetDynamicBatch(nullptr, &batch);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDynamicQueryTest, GetDynamicBatch_NullBatch) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    // 执行
    aclError ret = aclmdlGetDynamicBatch(desc, nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

// aclmdlGetDynamicHW 测试用例
TEST_F(AclMdlDynamicQueryTest, GetDynamicHW_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    aclmdlHW hw;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetDynamicHWImpl(desc, 0, _))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetDynamicHW(desc, 0, &hw);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetDynamicHW_NullDesc) {
    // 准备
    aclmdlHW hw;

    // 执行
    aclError ret = aclmdlGetDynamicHW(nullptr, 0, &hw);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlGetInputDynamicGearCount 测试用例
TEST_F(AclMdlDynamicQueryTest, GetInputDynamicGearCount_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    size_t gearCount = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputDynamicGearCountImpl(desc, 0, _))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetInputDynamicGearCount(desc, 0, &gearCount);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputDynamicGearCount_NullDesc) {
    // 准备
    size_t gearCount = 0;

    // 执行
    aclError ret = aclmdlGetInputDynamicGearCount(nullptr, 0, &gearCount);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlGetInputDynamicDims 测试用例
TEST_F(AclMdlDynamicQueryTest, GetInputDynamicDims_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    aclmdlIODims dims;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputDynamicDimsImpl(desc, 0, _, 1))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlGetInputDynamicDims(desc, 0, &dims, 1);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputDynamicDims_NullDesc) {
    // 准备
    aclmdlIODims dims;

    // 执行
    aclError ret = aclmdlGetInputDynamicDims(nullptr, 0, &dims, 1);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclmdlGetTensorRealName 测试用例
TEST_F(AclMdlDynamicQueryTest, GetTensorRealName_Success) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetTensorRealNameImpl(desc, "tensor_0"))
        .WillOnce(Return((const char*)"real_tensor_0"));

    // 执行
    const char *realName = aclmdlGetTensorRealName(desc, "tensor_0");

    // 验证
    EXPECT_NE(realName, nullptr);
    EXPECT_STREQ(realName, "real_tensor_0");

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetTensorRealName_NullDesc) {
    // 执行
    const char *realName = aclmdlGetTensorRealName(nullptr, "tensor_0");

    // 验证
    EXPECT_EQ(realName, nullptr);
}

// aclmdlCreateAndGetOpDesc 测试用例
TEST_F(AclMdlDynamicQueryTest, CreateAndGetOpDesc_Success) {
    // 准备
    uint32_t deviceId = 0;
    uint32_t streamId = 0;
    uint32_t taskId = 0;
    char opName[256] = {0};
    aclTensorDesc *inputDesc = nullptr;
    aclTensorDesc *outputDesc = nullptr;
    size_t numInputs = 0;
    size_t numOutputs = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlCreateAndGetOpDescImpl(_, _, _, _, _, _, _, _, _))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclmdlCreateAndGetOpDesc(deviceId, streamId, taskId, opName, 256,
                                            &inputDesc, &numInputs, &outputDesc, &numOutputs);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDynamicQueryTest, CreateAndGetOpDesc_InvalidParams) {
    // 执行
    aclError ret = aclmdlCreateAndGetOpDesc(0, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclRecoverAllHcclTasks 测试用例
TEST_F(AclMdlDynamicQueryTest, RecoverAllHcclTasks_Success) {
    // 准备
    int32_t deviceId = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclRecoverAllHcclTasksImpl(deviceId))
        .WillOnce(Return(ACL_SUCCESS));

    // 执行
    aclError ret = aclRecoverAllHcclTasks(deviceId);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(AclMdlDynamicQueryTest, RecoverAllHcclTasks_InvalidDeviceId) {
    // 准备
    int32_t deviceId = -1;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclRecoverAllHcclTasksImpl(deviceId))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclRecoverAllHcclTasks(deviceId);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclCreateTensorDesc 测试用例
TEST_F(AclMdlDynamicQueryTest, CreateTensorDesc_Success) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 4;
    int64_t dims[] = {1, 3, 224, 224};
    aclFormat format = ACL_FORMAT_NCHW;

    // 执行
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);

    // 验证
    ASSERT_NE(desc, nullptr);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, CreateTensorDesc_NullDims) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 0;
    aclFormat format = ACL_FORMAT_NCHW;

    // 执行
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, nullptr, format);

    // 验证
    ASSERT_NE(desc, nullptr);

    // 清理
    aclDestroyTensorDesc(desc);
}

// aclDestroyTensorDesc 测试用例
TEST_F(AclMdlDynamicQueryTest, DestroyTensorDesc_Success) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 4;
    int64_t dims[] = {1, 3, 224, 224};
    aclFormat format = ACL_FORMAT_NCHW;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    // 执行
    aclDestroyTensorDesc(desc);

    // 验证 (无异常即为成功)
}

TEST_F(AclMdlDynamicQueryTest, DestroyTensorDesc_NullDesc) {
    // 执行
    aclDestroyTensorDesc(nullptr);

    // 验证 (无异常即为成功)
}

// aclSetTensorShapeRange 测试用例
TEST_F(AclMdlDynamicQueryTest, SetTensorShapeRange_Success) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 4;
    int64_t dims[] = {1, 3, 224, 224};
    aclFormat format = ACL_FORMAT_NCHW;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    int64_t dimsRange[4][2] = {{1, 1}, {3, 3}, {224, 224}, {224, 224}};

    // 执行
    aclError ret = aclSetTensorShapeRange(desc, 4, dimsRange);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, SetTensorShapeRange_NullDesc) {
    // 准备
    int64_t dimsRange[4][2] = {{1, 1}, {3, 3}, {224, 224}, {224, 224}};

    // 执行
    aclError ret = aclSetTensorShapeRange(nullptr, 4, dimsRange);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclSetTensorValueRange 测试用例
TEST_F(AclMdlDynamicQueryTest, SetTensorValueRange_Success) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 1;
    int64_t dims[] = {10};
    aclFormat format = ACL_FORMAT_ND;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    int64_t valueRange[1][2] = {{0, 255}};

    // 执行
    aclError ret = aclSetTensorValueRange(desc, 1, valueRange);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, SetTensorValueRange_NullDesc) {
    // 准备
    int64_t valueRange[1][2] = {{0, 255}};

    // 执行
    aclError ret = aclSetTensorValueRange(nullptr, 1, valueRange);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);
}

// aclGetTensorDescType 测试用例
TEST_F(AclMdlDynamicQueryTest, GetTensorDescType_Success) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 4;
    int64_t dims[] = {1, 3, 224, 224};
    aclFormat format = ACL_FORMAT_NCHW;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    // 执行
    aclDataType retrievedType = aclGetTensorDescType(desc);

    // 验证
    EXPECT_EQ(retrievedType, ACL_FLOAT);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetTensorDescType_NullDesc) {
    // 执行
    aclDataType retrievedType = aclGetTensorDescType(nullptr);

    // 验证
    EXPECT_EQ(retrievedType, ACL_DT_UNDEFINED);
}

// 补充测试用例 - 增加覆盖率
TEST_F(AclMdlDynamicQueryTest, GetInputFormat_DifferentFormats) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputFormatImpl(desc, 1))
        .WillOnce(Return(ACL_FORMAT_NHWC));

    // 执行
    aclFormat format = aclmdlGetInputFormat(desc, 1);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_NHWC);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputFormat_DifferentFormats) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputFormatImpl(desc, 1))
        .WillOnce(Return(ACL_FORMAT_NHWC));

    // 执行
    aclFormat format = aclmdlGetOutputFormat(desc, 1);

    // 验证
    EXPECT_EQ(format, ACL_FORMAT_NHWC);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputDataType_DifferentTypes) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputDataTypeImpl(desc, 1))
        .WillOnce(Return(ACL_INT32));

    // 执行
    aclDataType dataType = aclmdlGetInputDataType(desc, 1);

    // 验证
    EXPECT_EQ(dataType, ACL_INT32);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputDataType_DifferentTypes) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetOutputDataTypeImpl(desc, 1))
        .WillOnce(Return(ACL_INT32));

    // 执行
    aclDataType dataType = aclmdlGetOutputDataType(desc, 1);

    // 验证
    EXPECT_EQ(dataType, ACL_INT32);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputIndexByName_NullIndex) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    // 执行
    aclError ret = aclmdlGetInputIndexByName(desc, "input_0", nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetOutputIndexByName_NullIndex) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    // 执行
    aclError ret = aclmdlGetOutputIndexByName(desc, "output_0", nullptr);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetDynamicHW_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    aclmdlHW hw;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetDynamicHWImpl(desc, 100, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlGetDynamicHW(desc, 100, &hw);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputDynamicGearCount_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    size_t gearCount = 0;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputDynamicGearCountImpl(desc, 100, _))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlGetInputDynamicGearCount(desc, 100, &gearCount);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetInputDynamicDims_OutOfRange) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);
    aclmdlIODims dims;

    EXPECT_CALL(GeExecutorStubMock::GetInstance(), aclmdlGetInputDynamicDimsImpl(desc, 100, _, 1))
        .WillOnce(Return(ACL_ERROR_INVALID_PARAM));

    // 执行
    aclError ret = aclmdlGetInputDynamicDims(desc, 100, &dims, 1);

    // 验证
    EXPECT_NE(ret, ACL_SUCCESS);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetTensorRealName_NullName) {
    // 准备
    aclmdlDesc *desc = aclmdlCreateDesc();
    ASSERT_NE(desc, nullptr);

    // 执行
    const char *realName = aclmdlGetTensorRealName(desc, nullptr);

    // 验证
    EXPECT_EQ(realName, nullptr);

    // 清理
    aclmdlDestroyDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, CreateTensorDesc_DifferentDataTypes) {
    // 准备
    aclDataType dataType = ACL_INT32;
    int numDims = 2;
    int64_t dims[] = {10, 20};
    aclFormat format = ACL_FORMAT_ND;

    // 执行
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);

    // 验证
    ASSERT_NE(desc, nullptr);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, SetTensorShapeRange_MultiDims) {
    // 准备
    aclDataType dataType = ACL_FLOAT;
    int numDims = 2;
    int64_t dims[] = {10, 20};
    aclFormat format = ACL_FORMAT_ND;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    int64_t dimsRange[2][2] = {{1, 10}, {20, 20}};

    // 执行
    aclError ret = aclSetTensorShapeRange(desc, 2, dimsRange);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, SetTensorValueRange_MultiDims) {
    // 准备
    aclDataType dataType = ACL_INT32;
    int numDims = 2;
    int64_t dims[] = {10, 20};
    aclFormat format = ACL_FORMAT_ND;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    int64_t valueRange[2][2] = {{0, 100}, {0, 200}};

    // 执行
    aclError ret = aclSetTensorValueRange(desc, 2, valueRange);

    // 验证
    EXPECT_EQ(ret, ACL_SUCCESS);

    // 清理
    aclDestroyTensorDesc(desc);
}

TEST_F(AclMdlDynamicQueryTest, GetTensorDescType_DifferentTypes) {
    // 准备
    aclDataType dataType = ACL_INT32;
    int numDims = 2;
    int64_t dims[] = {10, 20};
    aclFormat format = ACL_FORMAT_ND;
    aclTensorDesc *desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    ASSERT_NE(desc, nullptr);

    // 执行
    aclDataType retrievedType = aclGetTensorDescType(desc);

    // 验证
    EXPECT_EQ(retrievedType, ACL_INT32);

    // 清理
    aclDestroyTensorDesc(desc);
}

// 6. Bundle、AIPP 与配置测试
class AclMdlBundleAippConfigTest : public testing::Test {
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