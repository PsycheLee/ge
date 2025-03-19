
file(GLOB_RECURSE AUTO_FUSE_TEST_SRCS CONFIGURE_DEPENDS "*.cc")
file(GLOB_RECURSE SYMBOLIC_INFERSHAPE_SRCS CONFIGURE_DEPENDS "${AIR_CODE_DIR}/compiler/graph/optimize/symbolic/*.cc")

add_executable(ut_libautofusion_autofuse
        ${AUTO_FUSE_TEST_SRCS} ${AUTO_FUSE_SRCS} ${SYMBOLIC_INFERSHAPE_SRCS})

set_target_properties(ut_libautofusion_autofuse PROPERTIES CXX_STANDARD 17)

target_compile_options(ut_libautofusion_autofuse PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal -Werror
)

target_compile_definitions(ut_libautofusion_autofuse PRIVATE
        google=ascend_private
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
)

target_include_directories(ut_libautofusion_autofuse PRIVATE
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/compiler/
        ${AIR_CODE_DIR}/base/
        ${AIR_CODE_DIR}/compiler/graph/optimize/autofuse
        ${AIR_CODE_DIR}/tests/depends/
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/framework/
        ${AIR_CODE_DIR}/tests/depends/op_stub
        ${AIR_CODE_DIR}/tests/framework/ge_graph_dsl/include
        ${AIR_CODE_DIR}/tests/framework/easy_graph/include
        ${AIR_CODE_DIR}/base/ascgen-dev/inc
        ${AIR_CODE_DIR}/tests/framework/ge_runtime_stub/include
        ${ASCGEN_DIR}
        ${ASCGEN_DIR}/autofuse
        ${ASCGEN_DIR}/autofuse/inc
)

target_link_libraries(ut_libautofusion_autofuse PRIVATE
        ge_common
        ge_common_base
        ge_graph_dsl
        metadef_headers
        graphengine
        GTest::gtest
        GTest::gtest_main
        GTest::gmock
        GTest::gmock_main
        eager_graph_builder_lib
        metadef_graph
        intf_pub_cxx17
        gert_op_impl
        ge_runtime_stub
        aihac_autofusion
        json
)

include(CTest)
enable_testing()
add_test(NAME test COMMAND ut_libautofusion_autofuse)