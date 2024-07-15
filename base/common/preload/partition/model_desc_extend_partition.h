/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_BASE_COMMON_PRELOAD_MODEL_DESC_EXTEND_PARTITION_H
#define AIR_BASE_COMMON_PRELOAD_MODEL_DESC_EXTEND_PARTITION_H
#include "framework/common/types.h"
#include "framework/common/tlv/nano_common_desc.h"
#include "common/preload/partition/model_partition_base.h"

namespace ge {
class ModelDescExtendPartition : public ModelPartitionBase {
 public:
  ModelDescExtendPartition() = default;
  virtual ~ModelDescExtendPartition() = default;
  virtual Status Init(const GeModelPtr &ge_model, const uint8_t type = 0U) override;

  void GenModelDescExtendPartitonLen();
  Status SaveModelDescExtendPartitonTlv();
  Status SaveModelGlobalDataInfoTlv();
  Status UpdateBuffer(const void *src, const size_t count);

 protected:
  uint8_t *des_addr_ = nullptr;
  uint32_t des_size_ = 0U;
};
}  // namespace ge
#endif