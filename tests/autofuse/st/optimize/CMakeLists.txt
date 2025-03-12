
add_executable(optimize_st optimize_st.cpp)

target_link_libraries(optimize_st PRIVATE
        error_manager
        symbolic_expr
        optimize
        ascend_ir
        ascir_register
        ascgen_common
        graph
        GTest::Main
        asc_slog_stub
)