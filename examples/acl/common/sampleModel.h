/**
* @file sampleModel.h
*
* Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/

#ifndef SAMPLE_ACL_COMMON_SAMPLE_MODEL_H_
#define SAMPLE_ACL_COMMON_SAMPLE_MODEL_H_

#include <cstdlib>
#include "acl/acl.h"
#include "utils.h"

class AclModelWeight {
public:
    AclModelWeight(size_t modelWeightSize)
    {
        modelWeightSize_ = modelWeightSize;
        CHECK(aclrtMalloc(&modelWeightPtr_, modelWeightSize_, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ~AclModelWeight()
    {
        CHECK(aclrtFree(modelWeightPtr_));
        modelWeightPtr_ = nullptr;
        modelWeightSize_ = 0;
    }
    size_t GetModelWeightSize();
    void *GetModelWeightPrt();
private:
    size_t modelWeightSize_;
    void *modelWeightPtr_;
};

class AclModelWork {
public:
    AclModelWork(size_t modelWorkSize)
    {
        modelWorkSize_ = modelWorkSize;
        CHECK(aclrtMalloc(&modelWorkPtr_, modelWorkSize_, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ~AclModelWork()
    {
        CHECK(aclrtFree(modelWorkPtr_));
        modelWorkPtr_ = nullptr;
        modelWorkSize_ = 0;
    }
    size_t GetModelWorkSize();
    void *GetModelWorkPtr();
private:
    size_t modelWorkSize_;
    void *modelWorkPtr_;
};

class AclModelDesc {
public:
    AclModelDesc(uint32_t modelId)
    {
        modelDesc_ = aclmdlCreateDesc();
        CHECK_NOT_NULL(modelDesc_);
        CHECK(aclmdlGetDesc(modelDesc_, modelId));
    }
    ~AclModelDesc()
    {
        CHECK(aclmdlDestroyDesc(modelDesc_));
        modelDesc_ = nullptr;
    }
    aclmdlDesc *GetModelDesc();
private:
    aclmdlDesc *modelDesc_;
};

class AclModelInput {
public:
    AclModelInput(void *inputDataBuffer, size_t bufferSize, aclmdlDesc *modelDesc);
    ~AclModelInput();
    aclmdlDataset *GetDataSet();
private:
    aclmdlDataset *dataset_;
};

class AclModelOutput {
public:
    AclModelOutput(aclmdlDesc *modelDesc);
    ~AclModelOutput();
    aclmdlDataset *GetDataSet();
private:
    aclmdlDataset *dataset_;
};

#endif  // SAMPLE_ACL_COMMON_SAMPLE_MODEL_H_