#
#add_executable(optimize_st optimize_st.cpp)
#
#target_link_libraries(optimize_st PRIVATE
#        error_manager
#        aihac_symbolizer
#        optimize
#        aihac_ir
#        aihac_ir_register
#        ascgen_common
#        graph
#        GTest::Main
#        asc_slog_stub
#)


set(OPTIMIZE_ROOT_DIR ${CODE_ROOT_DIR}/src/optimize)
file(GLOB_RECURSE OPTIMIZE_SRC_FILES CONFIGURE_DEPENDS
        "${OPTIMIZE_ROOT_DIR}/*.cpp"
)

file(GLOB_RECURSE OPTIMIZE_TEST_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_executable(optimize_st
        test.cpp
        ${OPTIMIZE_SRC_FILES}
        ${OPTIMIZE_TEST_FILES}
)

set(ASCGEN_DT_COMPILE_OPTION
        -O0
        -g
        --coverage -fprofile-arcs -ftest-coverage
        -fsanitize=address -fsanitize=leak -fsanitize-recover=address
)

set(ASCGEN_COMMON_LINK_OPTION
        -fsanitize=address -fsanitize=leak -fsanitize-recover=address
        -lrt -ldl -lgcov
)

target_compile_options(optimize_st PRIVATE ${ASCGEN_DT_COMPILE_OPTION}
        -Werror=format
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal
        #        -Werror
        -Wno-subobject-linkage
)

target_link_libraries(optimize_st ${ASCGEN_COMMON_LINK_OPTION}
        optimize
        ascir
        aihac_ir
        aihac_ir_register
        ascgen_common
        asc_slog_stub
        error_manager
        graph
        e2e
        GTest::gtest
)
