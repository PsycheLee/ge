set(AUTOFUSION_ROOT_DIR ${CODE_ROOT_DIR}/src/autofuse)
file(GLOB_RECURSE AUTOFUSION_SRC_FILES CONFIGURE_DEPENDS
        "${AUTOFUSION_ROOT_DIR}/*.cpp"
        )

file(GLOB_RECURSE AUTOFUSION_TEST_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_executable(autofusion_st
        test.cpp
        ${OPTIMIZE_SRC_FILES}
        ${AUTOFUSION_TEST_FILES}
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

target_compile_options(autofusion_st PRIVATE ${ASCGEN_DT_COMPILE_OPTION}
        -Werror=format
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal
        -Wno-subobject-linkage
        )

target_include_directories(autofusion_st PUBLIC
        ${CODE_ROOT_DIR}/tests/ut/framework/easy_graph/include
        ${CODE_ROOT_DIR}/tests/ut/framework/ge_graph_dsl/include
        ${CODE_ROOT_DIR}/tests/eager_style_graph_builder
        )

target_link_libraries(autofusion_st ${ASCGEN_COMMON_LINK_OPTION}
        aihac_autofusion
        easy_graph_b
        ge_graph_dsl_b
        eager_graph_builder_lib
        graph_base
        graph
        metadef_headers
        aihac_symbolizer
        GTest::gtest
        GTest::gtest_main
        asc_slog_stub
        json
        GTest::gtest
)
