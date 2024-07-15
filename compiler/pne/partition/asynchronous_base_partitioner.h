/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_COMPILE_PNE_PARTITION_ASYNCHRONOUS_BASE_PARTITION_H_
#define GE_COMPILE_PNE_PARTITION_ASYNCHRONOUS_BASE_PARTITION_H_

#include "graph/partition/base_partitioner.h"

namespace ge {
class AsynchronousBasePartitioner : public BasePartitioner {
 public:
  explicit AsynchronousBasePartitioner(ge::ComputeGraphPtr graph) : BasePartitioner(std::move(graph)) {}
  ~AsynchronousBasePartitioner() override = default;
  Status Partition() override;

 protected:
  Status BuildPartitionSubgraph() override;
  virtual Status PreProcessGraph() = 0;
  virtual Status PostProcessGraph() = 0;
 private:
  Status SetGraphId() const;
};
}

#endif  // GE_COMPILE_PNE_PARTITION_ASYNCHRONOUS_BASE_PARTITION_H_
