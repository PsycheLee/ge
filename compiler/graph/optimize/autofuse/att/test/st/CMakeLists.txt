set (CMAKE_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")
set (CMAKE_C_FLAGS   "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")

SET(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)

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

add_executable(att_st
        #testcase/test_generator.cpp
        ${SOURCES}
        )

target_include_directories(att_st PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/test/st/testcase
        )

target_compile_options(att_st PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        # -Werror
        )
add_compile_options(-std=c++11)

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
        )
