
add_executable(optimize_st optimize_st.cpp)

target_link_libraries(optimize_st PUBLIC
        error_manager
        symbolic_expr
        ascir
        autofuse_backend
        GTest::Main
)