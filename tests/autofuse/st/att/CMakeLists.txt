set (CMAKE_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")
set (CMAKE_C_FLAGS   "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g -fsanitize=address -fsanitize=leak -fsanitize-recover=address")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=address -fsanitize=leak -fsanitize-recover=address")

message(STATUS "Using environment variable LD_LIBRARY_PATH: $ENV{LD_LIBRARY_PATH}")
message(STATUS "Using environment variable ASCEND_INSTALL_LIB_PATH: ${ASCEND_INSTALL_LIB_PATH}")
set(CMAKE_BUILD_TYPE Debug)

set(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../)
set(ATT_DIR ${TOP_DIR}/att)

add_compile_definitions(TOP_DIR=\"${TOP_DIR}\")
add_compile_definitions(ST_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\")

file(GLOB SOURCES
testcase/matmul/*.cpp
testcase/ffn/*.cpp
testcase/dtree/*.cpp
testcase/att_st_test/att_test.cpp
testcase/test_expr/*.cpp
testcase/dtree/*.cpp
testcase/solver_pass_gen/axes_reorder_solver_gen/*.cpp
testcase/solver_pass_gen/general_solver_gen/*.cpp
testcase/solver_pass_gen/l2_solver_gen/*.cpp
testcase/solver_pass_gen/l0_solver_gen/*.cpp
testcase/solver_pass/l0_solver/*.cpp
testcase/solver_pass/l2_solver/*.cpp
testcase/solver_pass/general_solver/*.cpp
testcase/solver_pass_manager/*.cpp
testcase/select_model/*.cpp
testcase/stub/*.cpp
testcase/utils_test/*.cpp
testcase/gen_model_info/*.cpp
testcase/gen_model_info/api_tiling_gen/*.cpp
testcase/gen_model_info/api_tiling_gen/api/*.cpp
testcase/test_log/*.cpp
testcase/add_layer_norm/test_add_layer_norm.cpp
testcase/add_layer_norm/add_layer_norm.cpp
testcase/concat/*.cpp
#testcase/e2e_st_test/*.cpp
testcase/profiler_e2e/*.cpp
testcase/e2e_brc_buf/*.cpp
#testcase/check_input/*.cpp
#testcase/add_layer_norm/*.cpp
#testcase/decision_tree/*.cpp
#testcase/decision_tree/samples/*.cpp
#testcase/decision_tree/graphs/fa/*.cpp
#testcase/decision_tree/graphs/add_layer_norm/*.cpp
)

file(GLOB DEPENDS
        ${ATT_PATH}/sample/depends/fake/*.cpp
        )

add_executable(att_st
        ${DEPENDS}
        ${SOURCES}
        testcase/lib/transpose/confusion_transpose_tilingdata.h
        testcase/kernel_tiling/kernel_tiling.h
)
target_link_directories(att_st PRIVATE ${ASCEND_INSTALL_LIB_PATH})
target_include_directories(att_st PRIVATE
        testcase
        ${TOP_DIR}
        ${TOP_DIR}/common
        ${TOP_DIR}/base
        ${ATT_DIR}/dtree
        ${ATT_DIR}/util
        ${ATT_DIR}/common_utils
        ${ATT_DIR}/generator
        ${ATT_DIR}/generator/preprocess
        ${ATT_DIR}/generator/solver_pass_gen
        ${ATT_DIR}/gen_model_info
        ${ATT_DIR}/sample/depends/fake
        ${ASCEND_INSTALL_PATH}/include
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
        ${CMAKE_BINARY_DIR}/tests/depends/ascir_builtin_ops
)

target_compile_options(att_st PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -fpermissive
        )
target_compile_definitions(att_st PRIVATE ASCEND_INSTALL_PATH="${ASCEND_INSTALL_PATH}")

target_link_options(att_st PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )

target_link_libraries(att_st
        GTest::gtest GTest::gtest_main -lgcov
        symengine
        Boost::boost
        atrace
        att
        asc_slog_stub
        slog
        aihac_ir
        aihac_symbolizer
        ascir_custom_ops_headers
        ascir_ops_headers
        aihac_ir_register
        register
        graph_base
        graph
        exe_graph
        lowering
        rt2_registry_static
        error_manager
        c_sec
        json
        ascend_protobuf
        )
add_dependencies(att_st ascir_custom_ops)