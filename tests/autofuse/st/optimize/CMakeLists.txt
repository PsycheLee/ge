
add_executable(optimize_st optimize_st.cpp)

target_link_libraries(optimize_st PRIVATE
        error_manager
        aihac_symbolizer
        optimize
        aihac_ir
        aihac_ir_register
        ascgen_common
        graph
        GTest::Main
        asc_slog_stub
)