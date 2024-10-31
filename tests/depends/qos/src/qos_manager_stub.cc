/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <cstdint>
#include "lib_qos_manager.h"
#include <iostream>
#include "runtime/base.h"


extern std::string g_qos_manager_stub_mock;
std::string g_qos_manager_stub_mock = "";

extern std::string g_qos_manager_ret;
std::string g_qos_manager_ret = "";
// 根据业务流标签，获取该业务流标签对应的MPMAID和Qos优先级
QosErrorCode QosGetStreamQos(QosStreamType label, int devId, QosConfig* info) {
    if (static_cast<int>(label) == -1) {
        return QosErrorCode::QOS_ILLEGAL_PARA;
    } else {
        switch (static_cast<int>(label))
        {
        case 1:
            info->qos = 1;
            info->mpamId = 1;
            break;
        default:
            break;
        }
    }
    return QosErrorCode::QOS_SUCCESS;
}

QosErrorCode QosGetStreamEngineQos(QosStreamType label, QosEngineType engine, const std::string &op, int devId, QosConfig* info) {
  if (g_qos_manager_ret == "ERROR") {
    return QosErrorCode::QOS_INIT_ERROR;
  }
  if (static_cast<int>(label) == -1) {
    return QosErrorCode::QOS_ILLEGAL_PARA;
  } else {
    switch (static_cast<int>(label))
    {
      case 1:
        info->qos = 1;
        info->mpamId = 1;
        break;
      default:
        break;
    }
  }
  return QosErrorCode::QOS_SUCCESS;
}

// 返回Qos功能是否是能
// 未初始化，返回初始化错误， *en为false
QosErrorCode QosIsEnabled(bool* en){
    if (g_qos_manager_stub_mock == __FUNCTION__){
        *en = true;
        return QosErrorCode::QOS_SUCCESS;
    } 
    return QosErrorCode::QOS_SUCCESS;
}

QosErrorCode rtGetQosConfig(uint32_t parrallel_group_id, int32_t dev_id, QosConfig* info) {
if (g_qos_manager_ret == "ERROR") {
  return QosErrorCode::QOS_INIT_ERROR;
  }

  switch (parrallel_group_id)
  {
    case 1:
      info->qos = 1;
      info->mpamId = 1;
      break;
    case 0xFFFFFFFE:
      return QosErrorCode::QOS_NOT_FOUND;
    default:
      break;
  }
  return QosErrorCode::QOS_SUCCESS;
}

QosErrorCode rtGetQosEnableStatus(bool *en) {
  if (g_qos_manager_stub_mock == __FUNCTION__){
    *en = true;
    return QosErrorCode::QOS_SUCCESS;
  }
  *en = false;
  return QosErrorCode::QOS_SUCCESS;
}

QosErrorCode rtInitQosConfig(void) {
  return QosErrorCode::QOS_SUCCESS;
}

QosErrorCode rtIsParGidReserved(uint32_t parallel_group_id, bool* reserved) {
  if (parallel_group_id == static_cast<uint32_t>(QosStreamGroupId::STREAM_L2CACHE_PREFETCH_GROUP_ID)) {
    *reserved = true;
    return QosErrorCode::QOS_SUCCESS;
  }
  *reserved = false;
  return QosErrorCode::QOS_SUCCESS;
}
