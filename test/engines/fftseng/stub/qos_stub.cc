/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "lib_qos_manager.h""

QosErrorCode QosGetStreamQos(QosStreamType label, int devId, QosConfig* info)
{
  QosErrorCode ret;
  info->mpamId = 5;
  info->qos = 2;
  info->ns = 0;
  info->pmg = 1;
  ret = (devId == 1) ? QosErrorCode::QOS_SUCCESS : QosErrorCode::QOS_UNINIT_ERROR;
  return ret;
}

QosErrorCode rtGetQosConfig(uint32_t parallel_group_id, int devId, QosConfig* info)
{
  QosErrorCode ret;
  info->mpamId = 5;
  info->qos = 2;
  info->ns = 0;
  info->pmg = 1;
  ret = (devId == 1) ? QosErrorCode::QOS_SUCCESS : QosErrorCode::QOS_UNINIT_ERROR;
  return ret;
}

QosErrorCode QosIsEnabled(bool* en)
{
  *en = true;
  return QosErrorCode::QOS_SUCCESS;
}

QosErrorCode rtGetQosEnabledStatus(bool* en)
{
  *en = true;
  return QosErrorCode::QOS_SUCCESS;
}

