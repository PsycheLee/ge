set(COMMON_ROOT_DIR ${CODE_ROOT_DIR}/common)
file(GLOB_RECURSE COMMON_SRC_FILES CONFIGURE_DEPENDS
        "${COMMON_ROOT_DIR}/*.cpp"
        "${COMMON_ROOT_DIR}/*.cc"
)

file(GLOB_RECURSE COMMON_TEST_SRCS CONFIGURE_DEPENDS "*.cpp" "*.cc")
add_library(test_common_st OBJECT
        ${COMMON_TEST_SRCS}
        ${COMMON_SRC_FILES}
)
target_link_libraries(test_common_st
    ascgen_common
    json
    GTest::gtest)
