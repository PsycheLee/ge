# test/CMakeLists.txt
# Builds the no-hardware unit test executable for TensorMoveRemovePass.
#
# The test includes ../src/tensor_move_remove_pass.cpp directly, so the
# pass class definition is available without modifying production sources.
#
# Tests 3 & 4 load GE text-proto files via the pipeline:
#   TextFormat::ParseFromString → ge::proto::ModelDef → SerializeToString
#   → ge::Graph::LoadFromMem
# ge_ir.pb.cc is compiled with -Dgoogle=ascend_private; the TextFormat
# implementation comes from libascend_protobuf.so (ascend_private:: namespace).

set(UT_NAME tensor_move_remove_pass_ut)

# Path to ge_ir.pb.{h,cc} generated during the ge_open cmake build
set(GE_OPEN_BUILD /home/hugo/code/ge_open/cmake-build-default)
# Path to ascend_protobuf headers + shared library (ascend_private:: namespace)
# This is the same protobuf that CANN ships; ge_ir.pb.cc is compiled with
# -Dgoogle=ascend_private so both the .pb.cc initialiser and our TextFormat
# calls land in ascend_private::protobuf — no clash with any google::protobuf
# that might already be registered by CANN's own shared libraries.
set(ASCEND_PROTOBUF_ROOT /home/hugo/ascend_pkg/3rd_pkg/ascend_protobuf)

add_executable(${UT_NAME}
    test_tensor_move_remove_pass.cpp
)

# ge::proto::ModelDef symbols come from libgraph_base.so (already linked below).
# We must NOT compile ge_ir.pb.cc ourselves: doing so would register ge_ir.proto
# a second time (libgraph_base.so already registered it at startup) and crash.

target_compile_options(${UT_NAME} PRIVATE
    ${common_compile_options}
)

target_compile_definitions(${UT_NAME} PRIVATE
    ${common_compile_definitions}
)

target_include_directories(${UT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}                    # proto_graph_util.h
    ${PROJECT_SOURCE_DIR}/src                      # tensor_move_remove_pass.h (if needed)
    ${ASCEND_PATH}/opp/built-in/op_proto/inc
    ${INCLUDE_DIR}/graph
    ${INCLUDE_DIR}/ge
    ${INCLUDE_DIR}/register
    ${INCLUDE_DIR}
    ${INCLUDE_DIR}/external
    ${PROJECT_BINARY_DIR}/generated_ops            # es_all_ops.h, es_TensorMove.h, …
    ${GE_OPEN_BUILD}/proto/ge/proto               # ge_ir.pb.h
    ${ASCEND_PROTOBUF_ROOT}/include               # google/protobuf/text_format.h (ascend_private ns)
)

target_link_directories(${UT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stubs      # libascend_hal.so stub (no-hardware)
    ${ASCEND_PATH}/lib64/stub
    ${ASCEND_PATH}/lib64/
    /home/hugo/ascend_pkg/3rd_pkg/ascend_protobuf/lib  # libascend_protobuf.so (ascend_private ns)
)

target_link_libraries(${UT_NAME} PRIVATE
    -Wl,--no-as-needed
    graph
    graph_base
    register
    ge_compiler
    eager_style_graph_builder_base
    c_sec
    ascend_hal                              # stub: satisfies libruntime/libascend_dump deps
    -Wl,--as-needed
    ascend_protobuf                         # ascend_private::protobuf for TextFormat + ge_ir.pb.cc
)

