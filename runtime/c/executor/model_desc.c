/* Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "model_desc.h"
#include "model_parse.h"
#include "framework/executor_c/ge_log.h"
#include "external/ge/ge_error_codes.h"
Status CheckOmHeadWithMem(const ModelData *model_data) {
  if (model_data->modelData == NULL) {
    GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "model is invalid.");
    return ACL_ERROR_GE_LOAD_MODEL;
  }

  ModelFileHeader *header = (ModelFileHeader *)model_data->modelData;
  if (header->magic != MODEL_FILE_MAGIC_NUM) {
    GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "om data is invalid.");
    return ACL_ERROR_GE_LOAD_MODEL;
  }
  return SUCCESS;
}

Status GetPartInfoFromModel(const ModelData *modelData, ModelPartition *partition) {
  uint8_t *base_addr = (uint8_t *)modelData->modelData;
  uint32_t partitionNum = 0U;
  Status ret = ParsePartitionPreProcess(modelData, &partitionNum);
  if (ret != SUCCESS) {
    GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "model parse failed. ret[%u]", ret);
    return ret;
  }

  size_t offset = sizeof(ModelFileHeader) + sizeof(ModelPartitionTable);
  size_t base_offset = offset + sizeof(ModelPartitionMemInfo) * partitionNum;
  uint64_t validLen = modelData->modelLen - base_offset;

  for (size_t i = 0UL; i < partitionNum; ++i) {
    ModelPartitionMemInfo *partitionMemInfo = (ModelPartitionMemInfo *)(base_addr + offset);
    if ((partitionMemInfo->mem_size == 0) || ((partitionMemInfo->mem_size + partitionMemInfo->mem_offset) > validLen)) {
      GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "partition type %d, mem_size is %zu offset is %zu, model_len is %zu, invalid",
             partitionMemInfo->type, (size_t)partitionMemInfo->mem_size, (size_t)partitionMemInfo->mem_offset,
             (size_t)modelData->modelLen);
      return ACL_ERROR_GE_INTERNAL_ERROR;
    }
    if (partitionMemInfo->type == partition->type) {
      partition->size = (uint32_t)partitionMemInfo->mem_size;
      if (modelData->flag == NEED_READ_FROM_FD) {
        partition->data = (uint8_t *)mmMalloc(sizeof(uint8_t) * partition->size);
        if (partition->data == NULL) {
          return ACL_ERROR_GE_MEMORY_OPERATE_FAILED;
        }
        ret = ReadDataFromFd(modelData->fd, base_offset + partitionMemInfo->mem_offset, partitionMemInfo->mem_size,
                             partition->data);
        if (ret != SUCCESS) {
          mmFree(partition->data);
          partition->data = NULL;
          return ret;
        }
      } else {
        partition->data = base_addr + base_offset + partitionMemInfo->mem_offset;
      }
      return SUCCESS;
    }
    offset += sizeof(ModelPartitionMemInfo);
  }
  GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "cant find partition[%d]", partition->type);
  return ACL_ERROR_GE_INTERNAL_ERROR;
}

Status GetModelMemAndWeightSize(const ModelData *modelData, size_t *workSize, size_t *weightSize) {
  ModelPartition partition;
  partition.type = PRE_MODEL_DESC;
  Status ret = GetPartInfoFromModel(modelData, &partition);
  if (ret != SUCCESS) {
    GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "get part info from model failed.");
    return ret;
  }
  ModelDesc *model_desc = (ModelDesc *)((uint8_t *)partition.data);
  *workSize = model_desc->workspace_size;
  *weightSize = model_desc->weight_size;
  if (modelData->flag == NEED_READ_FROM_FD) {
    mmFree(partition.data);
    partition.data = NULL;
  }
  return SUCCESS;
}

static Status GetPartitionSizeFromMem(const ModelData *modelData,
                                      uint32_t partitionNum, GePartitionSize *mdlPartitionSize) {
  size_t offset = sizeof(ModelFileHeader) + sizeof(ModelPartitionTable);
  size_t base_offset = offset + partitionNum * sizeof(ModelPartitionMemInfo);
  uint64_t validLen = modelData->modelLen - base_offset;

  for (uint32_t i = 0; i < partitionNum; i++) {
    ModelPartitionMemInfo *partitionMemInfo = (ModelPartitionMemInfo *)((uint8_t *)modelData->modelData + offset);
    if ((partitionMemInfo->mem_size == 0) || (partitionMemInfo->mem_offset + partitionMemInfo->mem_size > validLen)) {
      GELOGE(ACL_ERROR_GE_INTERNAL_ERROR,
             "partition type %d, mem_size is %zu offset is %zu, model_len is %zu, invalid",
             partitionMemInfo->type, (size_t)partitionMemInfo->mem_size, (size_t)partitionMemInfo->mem_offset,
             (size_t)modelData->modelLen);
      return ACL_ERROR_GE_INTERNAL_ERROR;
    }
    switch (partitionMemInfo->type) {
      case WEIGHTS_DATA:
        mdlPartitionSize->weightSize = (size_t)partitionMemInfo->mem_size;
        break;
      case TBE_KERNELS:
        mdlPartitionSize->kernelSize = (size_t)partitionMemInfo->mem_size;
        break;
      case TASK_PARAM:
        mdlPartitionSize->kernelArgsSize = (size_t)partitionMemInfo->mem_size;
        break;
      case STATIC_TASK_DESC:
        mdlPartitionSize->staticTaskSize = (size_t)partitionMemInfo->mem_size;
        break;
      case DYNAMIC_TASK_DESC:
        mdlPartitionSize->dynamicTaskSize = (size_t)partitionMemInfo->mem_size;
        break;
      case PRE_MODEL_DESC: {
        ModelDesc *modelDesc =
            (ModelDesc *)((uint8_t *)modelData->modelData + base_offset + partitionMemInfo->mem_offset);
        mdlPartitionSize->workSize = (size_t)modelDesc->workspace_size;
        mdlPartitionSize->modelDescSize = sizeof(ModelDesc);
        break;
      }
      default:
        break;
    }
    offset += sizeof(ModelPartitionMemInfo);
  }
  return SUCCESS;
}

static Status GetPartitionSizeFromFd(mmFileHandle *fd, uint32_t partitionNum, GePartitionSize *mdlPartitionSize) {
  size_t offset = sizeof(ModelFileHeader) + sizeof(ModelPartitionTable);
  ModelPartitionMemInfo partitionMemInfos[MAX_PARTITION_NUM];
  size_t len = sizeof(ModelPartitionMemInfo) * partitionNum;
  Status ret = ReadDataFromFd(fd, offset, len, partitionMemInfos);
  if (ret != SUCCESS) {
    return ret;
  }

  for (uint32_t i = 0; i < partitionNum; i++) {
    if (partitionMemInfos[i].mem_size == 0) {
      GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "partition type %d, mem_size is 0, invalid", partitionMemInfos[i].type);
      return ACL_ERROR_GE_INTERNAL_ERROR;
    }
    switch (partitionMemInfos[i].type) {
      case WEIGHTS_DATA:
        mdlPartitionSize->weightSize = (size_t)partitionMemInfos[i].mem_size;
        break;
      case TBE_KERNELS:
        mdlPartitionSize->kernelSize = (size_t)partitionMemInfos[i].mem_size;
        break;
      case TASK_PARAM:
        mdlPartitionSize->kernelArgsSize = (size_t)partitionMemInfos[i].mem_size;
        break;
      case STATIC_TASK_DESC:
        mdlPartitionSize->staticTaskSize = (size_t)partitionMemInfos[i].mem_size;
        break;
      case DYNAMIC_TASK_DESC:
        mdlPartitionSize->dynamicTaskSize = (size_t)partitionMemInfos[i].mem_size;
        break;
      case PRE_MODEL_DESC: {
        ModelDesc modelDesc;
        offset += (len + partitionMemInfos[i].mem_offset);
        ret = ReadDataFromFd(fd, offset, sizeof(ModelDesc), (void *)(&modelDesc));
        if (ret != SUCCESS) {
          return ret;
        }
        mdlPartitionSize->workSize = (size_t)modelDesc.workspace_size;
        mdlPartitionSize->modelDescSize = sizeof(ModelDesc);
        break;
      }
      default:
        break;
    }
  }
  return SUCCESS;
}

Status GetModelPartitionSize(const ModelData *modelData, GePartitionSize *mdlPartitionSize) {
  uint32_t partitionNum;
  Status ret = ParsePartitionPreProcess(modelData, &partitionNum);
  if (ret != SUCCESS) {
    return ret;
  }
  if (modelData->flag == NEED_READ_FROM_FD) {
     ret = GetPartitionSizeFromFd(modelData->fd, partitionNum, mdlPartitionSize);
  } else {
     ret = GetPartitionSizeFromMem(modelData, partitionNum, mdlPartitionSize);
  }
  if (ret != SUCCESS) {
    GELOGE(ACL_ERROR_GE_INTERNAL_ERROR, "get partitionSize failed. ret = %u", ret);
  }
  return ret;
}

