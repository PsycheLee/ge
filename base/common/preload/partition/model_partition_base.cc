/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/preload/partition/model_partition_base.h"

namespace ge {
uint32_t ModelPartitionBase::DataSize() {
  GELOGD("ModelPartitionBase buff_size_:%u", buff_size_);
  return buff_size_;
}

std::shared_ptr<uint8_t> ModelPartitionBase::Data() {
  GE_ASSERT_NOTNULL(buff_, "buff is nullptr, size[%u]", buff_size_);
  return buff_;
}
}
