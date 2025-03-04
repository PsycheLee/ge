set (CMAKE_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")
set (CMAKE_C_FLAGS   "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g -fsanitize=address -fsanitize=leak -fsanitize-recover=address")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=address -fsanitize=leak -fsanitize-recover=address")

message(STATUS "Using environment variable LD_LIBRARY_PATH: $ENV{LD_LIBRARY_PATH}")
message(STATUS "Using environment variable ASCEND_INSTALL_LIB_PATH: ${ASCEND_INSTALL_LIB_PATH}")
set(CMAKE_BUILD_TYPE Debug)


file(GLOB SOURCES
testcase/matmul/*.cpp
testcase/ffn/*.cpp
testcase/dtree/*.cpp
testcase/att_st_test/att_test.cpp
testcase/test_expr/*.cpp
testcase/dtree/*.cpp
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
testcase/test_log/*.cpp
testcase/add_layer_norm/test_add_layer_norm.cpp
testcase/decision_tree/samples/*.cpp
testcase/decision_tree/graphs/fa/*.cpp
testcase/decision_tree/*.cpp
testcase/add_layer_norm/add_layer_norm.cpp
#testcase/e2e_st_test/*.cpp
#testcase/check_input/*.cpp
#testcase/add_layer_norm/*.cpp
#testcase/decision_tree/graphs/add_layer_norm/*.cpp
    )

file(GLOB DEPENDS
        ${TOP_DIR}/sample/depends/fake/*.cpp
        )

add_executable(att_st
        ${DEPENDS}
        ${SOURCES}
        )
target_link_directories(att_st PRIVATE ${ASCEND_INSTALL_LIB_PATH})
target_include_directories(att_st PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/ascir
        ${TOP_DIR}/dtree
        ${TOP_DIR}/ascir/generator
        ${TOP_DIR}/gen_model_info
        ${TOP_DIR}/dtree
        ${TOP_DIR}/test/st/testcase
        ${TOP_DIR}/base/metadef/inc/external
        ${TOP_DIR}/base/metadef/inc/graph
        ${TOP_DIR}/base/metadef/inc/graph/ascend_ir
        ${TOP_DIR}/base/metadef/inc
        ${TOP_DIR}/base/metadef/inc/graph/utils
        ${TOP_DIR}/base/metadef/graph
        ${TOP_DIR}/base/metadef
        ${TOP_DIR}/sample/depends/fake
        ${ASCEND_INSTALL_PATH}/include
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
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

target_link_libraries(att_st PRIVATE
        GTest::gtest GTest::gtest_main -lgcov
        symengine
        Boost::boost
        att
        ascend_ir
        symbolic_expr
        ascir_ops_headers
        ascir_register
        register
        graph_base
        graph
        exe_graph
        rt2_registry_static
        error_manager
        c_sec
        json
        ascend_protobuf
        )
