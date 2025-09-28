file(GLOB_RECURSE CODEGEN_COMMON_SRCS CONFIGURE_DEPENDS "*.cpp" "*.cc")

target_sources(aihac_codegen PRIVATE
    ${CODEGEN_COMMON_SRCS}
)
