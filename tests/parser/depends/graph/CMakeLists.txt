# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set(PARSER_PROTO_LIST
    "${AIR_CODE_DIR}/base/metadef/proto/om.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/ge_ir.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/task.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/attr_value.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/function.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/graph.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/graph_library.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/node_def.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/op_def.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/resource_handle.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/tensor.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/tensor_shape.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/types.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/tensorflow/versions.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/caffe/caffe.proto"
    "${AIR_CODE_DIR}/base/metadef/proto/onnx/ge_onnx.proto"
    #"${AIR_CODE_DIR}/base/metadef/proto/proto_inner/ge_onnx.proto"
)

protobuf_generate(ge PARSER_PROTO_SRCS PARSER_PROTO_HDRS ${PARSER_PROTO_LIST})


file(GLOB_RECURSE SRCS RELATIVE ${CMAKE_CURRENT_LIST_DIR}
        "src/attr_util_stub.cc"
        "src/opp_so_manager_stub.cc"
)

include_directories(${CMAKE_CURRENT_LIST_DIR})
include_directories(${CMAKE_BINARY_DIR}/proto/ge)
include_directories(${CMAKE_BINARY_DIR}/proto/ge/proto)
include_directories(${METADEF_DIR})

add_library(attr_util_stub STATIC
    ${SRCS} ${PARSER_PROTO_HDRS}
)

target_compile_definitions(attr_util_stub PRIVATE
    google=ascend_private
)

target_compile_options(attr_util_stub PRIVATE
    -O2 -g -fno-common
)

target_link_libraries(attr_util_stub PRIVATE
    intf_pub
    metadef_headers
    air_headers
    slog_headers
    ascend_protobuf
    c_sec
)
