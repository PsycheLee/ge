
file(GLOB_RECURSE AUTO_FUSE_TEST_SRCS CONFIGURE_DEPENDS "*.cc")
file(GLOB_RECURSE AUTO_FUSE_SRCS CONFIGURE_DEPENDS "${AIR_CODE_DIR}/compiler/graph/optimize/autofuse/*.cc")
file(GLOB_RECURSE INFERSHAPE_SRCS CONFIGURE_DEPENDS "${AIR_CODE_DIR}/compiler/graph/optimize/symbolic/infer_symbolic_shape/infer/*.cc")
file(GLOB_RECURSE SYMBOLIC_SRCS CONFIGURE_DEPENDS  "${AIR_CODE_DIR}/compiler/graph/optimize/symbolic/infer_symbolic_shape/*.cc")
add_executable(autofuse_test
        ${AUTO_FUSE_TEST_SRCS} ${AUTO_FUSE_SRCS}
        "${AIR_CODE_DIR}/tests/st/testcase/autofuse/test_symbolic_shape_inference.cc"
        "${AIR_CODE_DIR}/tests/ut/ge/graph/optimize/symbolic/symbolic_shape_test_utils.cc"
        ${AUTO_FUSE_TEST_SRCS} ${INFERSHAPE_SRCS}
        ${AUTO_FUSE_TEST_SRCS} ${SYMBOLIC_SRCS}
)

set_target_properties(autofuse_test PROPERTIES CXX_STANDARD 17)

target_compile_options(autofuse_test PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal -Werror
)

target_compile_definitions(autofuse_test PRIVATE
        google=ascend_private
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
)

target_include_directories(autofuse_test PRIVATE
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/base/
        ${AIR_CODE_DIR}/compiler/
        ${AIR_CODE_DIR}/compiler/graph/optimize/autofuse
        ${AIR_CODE_DIR}/tests/depends/
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/framework/
        ${AIR_CODE_DIR}/tests/depends/op_stub
        ${AIR_CODE_DIR}/tests/framework/ge_graph_dsl/include
        ${AIR_CODE_DIR}/tests/framework/easy_graph/include
        ${AIR_CODE_DIR}/tests/framework/ge_runtime_stub/include
        ${AIR_CODE_DIR}/tests/ut/ge/graph/optimize/symbolic
        ${AIR_CODE_DIR}/compiler/graph/optimize/symbolic/infer_symbolic_shape
        ${AIR_CODE_DIR}/compiler/graph/optimize/symbolic/infer_symbolic_shape/infer
        ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
        ${AIR_CODE_DIR}/base/ascgen-dev/inc
)

target_link_libraries(autofuse_test PRIVATE
        st_stubs
        ge_common
        ge_common_base
        ge_graph_dsl
        gert_op_impl
        ge_runtime_stub
        ge_compiler
        ge_running_env
        metadef_headers
        GTest::gtest
        GTest::gtest_main
        GTest::gmock
        GTest::gmock_main
        eager_graph_builder_lib
        metadef_graph
        intf_pub_cxx17
        gert_op_impl
)

include(CTest)
enable_testing()
add_test(NAME test COMMAND autofuse_test)