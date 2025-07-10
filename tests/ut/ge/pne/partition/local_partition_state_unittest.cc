/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/local_partition_state.h"
#include <gtest/gtest.h>
#include "common/ge_inner_error_codes.h"
#include "external/ge/ge_api_error_codes.h"

using namespace testing;
namespace ge {
namespace tp {
class LocalPartitionStateTest : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(LocalPartitionStateTest, AddConnectionFailTest) {
  LocalNodeConnections node_connections;
  NodeIo dst_node_io{"cast", 0};
  NodeIo src_node_io{"var", 0};
  EXPECT_EQ(node_connections.RecordNodeConnection(src_node_io, dst_node_io), SUCCESS);
  NodeIo src1_node_io{"data", 0};
  EXPECT_EQ(node_connections.RecordNodeConnection(src1_node_io, dst_node_io), PARAM_INVALID);
  EXPECT_EQ(node_connections.ToString(src1_node_io), "data:0");
}

}  // namespace tp
}  // namespace ge
