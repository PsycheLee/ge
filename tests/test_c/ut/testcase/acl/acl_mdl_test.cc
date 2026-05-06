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

#include "acl/acl.h"
#include "acl_ge_stub.h"
#include "acl/acl_base.h"
#include "model_desc_internal.h"
#include "vector.h"
#include "mmpa_api.h"
#include "ge_executor_stub.h"

#undef private
#undef protected

using namespace std;
using namespace testing;
using ::testing::Return;
using ::testing::Eq;
using ::testing::NotNull;
using ::testing::Invoke;
using ::testing::_;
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

// 3. 模型动态查询测试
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

// 4. Bundle 和 AIPP 配置测试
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

