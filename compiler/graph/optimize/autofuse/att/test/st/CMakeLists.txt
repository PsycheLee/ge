set (CMAKE_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")
set (CMAKE_C_FLAGS   "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")

SET(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(CMAKE_BUILD_TYPE Debug)
# option for generator axes tiling data, such as axis_loop_num, axis_tail_size ...
add_definitions(-DTILING_DATA_GEN=1)
if(DEFINED DEFINE_ASCIR)
file(GLOB SOURCES
    testcase/test_expr/*.cpp
    testcase/solver_pass_gen/general_solver_gen/*.cpp
    testcase/solver_pass_gen/l2_solver_gen/*.cpp
    testcase/solver_pass_gen/l0_solver_gen/*.cpp
    testcase/solver_pass/l0_solver/*.cpp
    testcase/solver_pass/l2_solver/*.cpp
    testcase/solver_pass/general_solver/*.cpp
    testcase/solver_pass_manager/*.cpp
    testcase/select_model/*.cpp
    testcase/stub/*.cpp
    testcase/att_st_test/att_test.cpp
    testcase/utils_test/*.cpp
    testcase/gen_model_info/*.cpp
    testcase/gen_model_info/api_tiling_gen/*.cpp
    )
else()
file(GLOB SOURCES
    testcase/test_expr/*.cpp
    testcase/solver_pass_gen/general_solver_gen/*.cpp
    testcase/solver_pass_gen/l2_solver_gen/*.cpp
    testcase/solver_pass_gen/l0_solver_gen/*.cpp
    testcase/solver_pass/l0_solver/*.cpp
    testcase/solver_pass/l2_solver/*.cpp
    testcase/solver_pass/general_solver/*.cpp
    testcase/solver_pass_manager/*.cpp
    testcase/stub/*.cpp
    testcase/att_st_test/att_test.cpp
    testcase/utils_test/*.cpp
    )
endif()

add_executable(att_st
        #testcase/test_generator.cpp
        ${SOURCES}
        )

set(ASCEND_ROOT $ENV{ASCEND_AICPU_PATH}) # e.g. /usr/local/Ascend/ascend-toolkit/latest
set(ASCEND_OPENSDK $ENV{ASCEND_CUSTOM_PATH}/opensdk/opensdk) # e.g. /usr/local/Ascend/latest/opensdk/opensdk
set(CMAKE_FIND_ROOT_PATH
        ${ASCEND_OPENSDK}/cmake
        ${ASCEND_OPENSDK}/gtest
        ${ASCEND_OPENSDK}/json)

find_package(slog)
target_include_directories(att_st PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/ascir
        ${TOP_DIR}/ascir/generator
        ${TOP_DIR}/gen_model_info
        ${TOP_DIR}/test/st/testcase
        ${TOP_DIR}/base/metadef/inc/external
        ${TOP_DIR}/base/metadef/inc/graph
        ${TOP_DIR}/base/metadef/inc
        ${TOP_DIR}/base/metadef/inc/graph/utils
        ${TOP_DIR}/base/metadef/graph
        ${TOP_DIR}/base/metadef
        ${INSTALL_BASE_DIR}/../../x86_64-linux/include
        )

target_compile_options(att_st PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -fpermissive
        )
add_compile_options(-std=c++14)

target_link_options(att_st PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        -L ${INSTALL_BASE_DIR}/lib
        )

if(DEFINED DEFINE_ASCIR)
target_link_libraries(att_st PRIVATE
        GTest::gtest GTest::gtest_main -lgcov
        symengine
        Boost::boost
        att
        ascend_ir
        ascir_ops_headers
        register
        graph graph_base gert
        exe_graph
        json
        )
else()
target_link_libraries(att_st PRIVATE
        GTest::gtest GTest::gtest_main -lgcov
        symengine
        Boost::boost
        att
        json
        )
endif()
